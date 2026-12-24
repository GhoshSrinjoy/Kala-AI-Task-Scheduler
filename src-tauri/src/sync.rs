use crate::error::{AppError, Result};
use crate::model::*;
use crate::providers::Connection;
use crate::state::AppState;
use chrono::{Duration, Utc};
use futures::{stream, StreamExt};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tauri::{AppHandle, Emitter, Manager};

pub const EVENT_DATA_CHANGED: &str = "data-changed";
pub const EVENT_SYNC_STATE: &str = "sync-state";

const PAST_DAYS: i64 = 180;
const FUTURE_DAYS: i64 = 540;
const CALENDARS_AT_ONCE: usize = 4;
const INTERVAL_SECS: u64 = 300;
const REFOCUS_AFTER_SECS: i64 = 60;

/// Rounded to the day so the CalDAV change marker stays comparable between runs.
fn window(now: chrono::DateTime<Utc>) -> (i64, i64, String) {
    let day = now.date_naive();
    let midnight = day.and_hms_opt(0, 0, 0).unwrap_or_default().and_utc();
    let from = midnight - Duration::days(PAST_DAYS);
    let to = midnight + Duration::days(FUTURE_DAYS);
    (from.timestamp_millis(), to.timestamp_millis(), day.to_string())
}

/// A calendar can be skipped when its ctag hasn't moved. The date is part of the
/// comparison because the window itself moves daily, and a series expands
/// differently once it does.
fn sync_marker(change_tag: Option<&str>, day: &str) -> Option<String> {
    change_tag.map(|tag| format!("{tag}|{day}"))
}

async fn sync_calendar(state: &AppState, conn: &Connection, cal: &Calendar, change_tag: Option<&str>, force: bool) -> Result<()> {
    let (from, to, day) = window(Utc::now());
    let marker = sync_marker(change_tag, &day);
    if !force && marker.is_some() && marker == cal.sync_token {
        return Ok(());
    }
    let events = conn.events(&cal.remote_id, from, to).await?;
    state.db.replace_events(&cal.id, from, to, &events)?;
    state.db.set_calendar_sync_token(&cal.id, marker.as_deref())?;
    Ok(())
}

async fn try_sync_account(state: &AppState, account: &Account) -> Result<()> {
    let conn = state.connect(account).await?;
    let remote = conn.calendars().await?;
    state.db.sync_calendars(&account.id, &remote)?;
    let tags: HashMap<&str, Option<&str>> =
        remote.iter().map(|c| (c.remote_id.as_str(), c.change_tag.as_deref())).collect();

    // Hidden calendars aren't fetched until they're shown again.
    let calendars: Vec<Calendar> =
        state.db.calendars_for_account(&account.id)?.into_iter().filter(|c| c.visible).collect();
    let conn = &conn;
    let jobs: Vec<_> = calendars
        .iter()
        .map(|cal| {
            let tag = tags.get(cal.remote_id.as_str()).copied().flatten();
            async move { (cal.name.clone(), sync_calendar(state, conn, cal, tag, false).await) }
        })
        .collect();
    let results: Vec<(String, Result<()>)> = stream::iter(jobs).buffer_unordered(CALENDARS_AT_ONCE).collect().await;

    // One unreachable calendar shouldn't stop the others, but it is still reported.
    let mut first_error = None;
    for (name, result) in results {
        if let Err(e) = result {
            log::warn!("calendar {name} failed to sync: {e}");
            first_error.get_or_insert(e);
        }
    }
    first_error.map_or(Ok(()), Err)
}

fn record_outcome(state: &AppState, account: &Account, result: Result<()>) {
    let now = Utc::now().timestamp_millis();
    let written = match result {
        Ok(()) => state.db.set_account_status(&account.id, STATUS_OK, None, Some(now)),
        Err(AppError::Offline) => state.db.set_account_status(&account.id, STATUS_OFFLINE, None, None),
        Err(e @ AppError::NeedsAuth(_)) => {
            state.db.set_account_status(&account.id, STATUS_NEEDS_AUTH, Some(&e.to_string()), None)
        }
        Err(e) => {
            log::warn!("{} account failed to sync: {e}", account.provider);
            state.db.set_account_status(&account.id, STATUS_ERROR, Some(&e.to_string()), None)
        }
    };
    if let Err(e) = written {
        log::error!("couldn't record sync status: {e}");
    }
}

/// Accounts sync side by side, and each one's failure stays its own.
pub async fn sync_all(app: &AppHandle) {
    let state = app.state::<Arc<AppState>>().inner().clone();
    let Ok(_guard) = state.sync_lock.try_lock() else { return };
    state.last_sync_started.store(Utc::now().timestamp(), Ordering::Relaxed);
    state.syncing.store(true, Ordering::Relaxed);
    let _ = app.emit(EVENT_SYNC_STATE, true);

    let accounts = state.db.accounts().unwrap_or_else(|e| {
        log::error!("couldn't read accounts: {e}");
        vec![]
    });
    let remote: Vec<&Account> = accounts.iter().filter(|a| a.provider != PROVIDER_LOCAL).collect();
    futures::future::join_all(remote.into_iter().map(|account| {
        let state = state.clone();
        let app = app.clone();
        async move {
            let result = try_sync_account(&state, account).await;
            record_outcome(&state, account, result);
            let _ = app.emit(EVENT_DATA_CHANGED, ());
        }
    }))
    .await;

    state.syncing.store(false, Ordering::Relaxed);
    let _ = app.emit(EVENT_SYNC_STATE, false);
    let _ = app.emit(EVENT_DATA_CHANGED, ());
}

pub fn sync_in_background(app: &AppHandle) {
    let app = app.clone();
    tauri::async_runtime::spawn(async move { sync_all(&app).await });
}

/// Called when the window regains focus, so returning to the app after a while
/// shows fresh data without syncing on every alt-tab.
pub fn sync_if_stale(app: &AppHandle) {
    let state = app.state::<Arc<AppState>>();
    let last = state.last_sync_started.load(Ordering::Relaxed);
    if Utc::now().timestamp() - last > REFOCUS_AFTER_SECS {
        sync_in_background(app);
    }
}

pub fn start_background_sync(app: &AppHandle) {
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        loop {
            sync_all(&app).await;
            tokio::time::sleep(std::time::Duration::from_secs(INTERVAL_SECS)).await;
        }
    });
}

/// Re-reads one calendar right after a write. It waits its turn behind any sync
/// already running, so a reply fetched before the write can't overwrite it.
pub async fn refresh_calendar(state: &AppState, conn: &Connection, cal: &Calendar) {
    let _guard = state.sync_lock.lock().await;
    if let Err(e) = sync_calendar(state, conn, cal, None, true).await {
        log::warn!("couldn't refresh calendar after a change: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn window_covers_past_and_future_and_is_stable_within_a_day() {
        let morning = Utc.with_ymd_and_hms(2026, 11, 2, 1, 0, 0).unwrap();
        let evening = Utc.with_ymd_and_hms(2026, 11, 2, 23, 0, 0).unwrap();
        assert_eq!(window(morning), window(evening));
        let (from, to, _) = window(morning);
        assert!(from < morning.timestamp_millis() && morning.timestamp_millis() < to);
    }

    #[test]
    fn unchanged_tag_matches_only_on_the_same_day() {
        assert_eq!(sync_marker(Some("a"), "2026-11-02"), sync_marker(Some("a"), "2026-11-02"));
        assert_ne!(sync_marker(Some("a"), "2026-11-02"), sync_marker(Some("a"), "2026-11-03"));
        assert_ne!(sync_marker(Some("a"), "2026-11-02"), sync_marker(Some("b"), "2026-11-02"));
    }

    #[test]
    fn providers_without_tags_never_match() {
        assert_eq!(sync_marker(None, "2026-11-02"), None);
    }
}
