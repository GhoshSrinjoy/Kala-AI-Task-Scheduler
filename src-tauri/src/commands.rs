use crate::chat::{self, ChatSnapshot, ChatState, Site};
use crate::db::LOCAL_ACCOUNT_ID;
use crate::error::{AppError, Result};
use crate::model::*;
use crate::oauth;
use crate::providers::{EventRef, NewEvent};
use crate::state::AppState;
use crate::sync::{self, EVENT_DATA_CHANGED};
use crate::vault::Secret;
use serde::Deserialize;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_opener::OpenerExt;

const SEARCH_LIMIT: i64 = 100;

type AppStateRef<'a> = State<'a, Arc<AppState>>;

fn data_changed(app: &AppHandle) {
    let _ = app.emit(EVENT_DATA_CHANGED, ());
}

fn focus_main(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

#[tauri::command]
pub async fn app_ready(app: AppHandle) -> Result<()> {
    if let Some(window) = app.get_webview_window("main") {
        window.show()?;
    }
    Ok(())
}

#[tauri::command]
pub async fn get_state(state: AppStateRef<'_>) -> Result<AppSnapshot> {
    Ok(AppSnapshot {
        accounts: state.db.accounts()?,
        calendars: state.db.calendars()?,
        syncing: state.syncing.load(Ordering::Relaxed),
    })
}

#[tauri::command]
pub async fn list_events(state: AppStateRef<'_>, from: i64, to: i64) -> Result<Vec<Event>> {
    state.db.events_in_range(from, to)
}

#[tauri::command]
pub async fn search_events(state: AppStateRef<'_>, query: String) -> Result<Vec<Event>> {
    let query = query.trim();
    if query.is_empty() {
        return Ok(vec![]);
    }
    state.db.search(query, SEARCH_LIMIT)
}

fn validated(mut draft: EventDraft) -> Result<EventDraft> {
    draft.title = draft.title.trim().to_string();
    if draft.title.is_empty() {
        draft.title = "New Event".into();
    }
    draft.location = draft.location.trim().to_string();
    draft.notes = draft.notes.trim_end().to_string();
    if draft.end < draft.start || (draft.all_day && draft.end == draft.start) {
        return Err(AppError::msg("The event has to end after it starts."));
    }
    Ok(draft)
}

fn writable_calendar(state: &AppState, id: &str) -> Result<Calendar> {
    let cal = state.db.calendar(id)?;
    if cal.read_only {
        return Err(AppError::msg("This calendar is read-only."));
    }
    Ok(cal)
}

fn is_local(cal: &Calendar) -> bool {
    cal.account_id == LOCAL_ACCOUNT_ID
}

/// A rejected credential during a write should light up the account's reconnect
/// prompt straight away rather than waiting for the next sync.
fn note_auth_failure(state: &AppState, account: &Account, err: &AppError) {
    if let AppError::NeedsAuth(message) = err {
        let _ = state.db.set_account_status(&account.id, STATUS_NEEDS_AUTH, Some(message), None);
    }
}

#[tauri::command]
pub async fn create_event(app: AppHandle, state: AppStateRef<'_>, draft: EventDraft) -> Result<()> {
    let draft = validated(draft)?;
    let cal = writable_calendar(&state, &draft.calendar_id)?;
    if is_local(&cal) {
        let remote_id = uuid::Uuid::new_v4().to_string();
        state.db.put_event(&cal.id, &local_event(remote_id, &draft))?;
    } else {
        let account = state.db.account(&cal.account_id)?;
        let new_event = NewEvent {
            title: draft.title.clone(),
            location: draft.location.clone(),
            notes: draft.notes.clone(),
            when: When { all_day: draft.all_day, start: draft.start, end: draft.end },
        };
        let result = async {
            let conn = state.connect(&account).await?;
            conn.create(&cal.remote_id, &new_event).await?;
            Ok::<_, AppError>(conn)
        }
        .await;
        match result {
            Ok(conn) => sync::refresh_calendar(&state, &conn, &cal).await,
            Err(e) => {
                note_auth_failure(&state, &account, &e);
                return Err(e);
            }
        }
    }
    data_changed(&app);
    Ok(())
}

fn local_event(remote_id: String, draft: &EventDraft) -> RemoteEvent {
    RemoteEvent {
        remote_id,
        title: draft.title.clone(),
        all_day: draft.all_day,
        start: draft.start,
        end: draft.end,
        location: draft.location.clone(),
        meeting_url: crate::text::find_meeting_url(&[&draft.location, &draft.notes]),
        notes: draft.notes.clone(),
        ..Default::default()
    }
}

#[tauri::command]
pub async fn update_event(app: AppHandle, state: AppStateRef<'_>, id: String, draft: EventDraft) -> Result<()> {
    let draft = validated(draft)?;
    let existing = state.db.event(&id)?;
    let cal = writable_calendar(&state, &existing.calendar_id)?;
    let patch = EventPatch::between(&existing, &draft);
    if patch.is_empty() {
        return Ok(());
    }
    if is_local(&cal) {
        state.db.put_event(&cal.id, &local_event(existing.remote_id.clone(), &draft))?;
        data_changed(&app);
        return Ok(());
    }
    let account = state.db.account(&cal.account_id)?;
    let conn = state.connect(&account).await.inspect_err(|e| note_auth_failure(&state, &account, e))?;
    let target = EventRef {
        remote_id: &existing.remote_id,
        etag: existing.etag.as_deref(),
        has_attendees: !existing.attendees.is_empty(),
    };
    let result = conn.update(&cal.remote_id, &target, &patch).await;
    if let Err(e) = &result {
        note_auth_failure(&state, &account, e);
    }
    // Refreshed on success and on a conflict alike: either way the local copy
    // is now out of date, and the conflict's message promises this happened.
    if !matches!(result, Err(AppError::NeedsAuth(_) | AppError::Offline)) {
        sync::refresh_calendar(&state, &conn, &cal).await;
        data_changed(&app);
    }
    result
}

#[tauri::command]
pub async fn delete_event(app: AppHandle, state: AppStateRef<'_>, id: String) -> Result<()> {
    let existing = state.db.event(&id)?;
    let cal = writable_calendar(&state, &existing.calendar_id)?;
    if is_local(&cal) {
        state.db.delete_event(&id)?;
        data_changed(&app);
        return Ok(());
    }
    let account = state.db.account(&cal.account_id)?;
    let conn = state.connect(&account).await.inspect_err(|e| note_auth_failure(&state, &account, e))?;
    let target = EventRef {
        remote_id: &existing.remote_id,
        etag: existing.etag.as_deref(),
        has_attendees: !existing.attendees.is_empty(),
    };
    let result = conn.delete(&cal.remote_id, &target).await;
    if let Err(e) = &result {
        note_auth_failure(&state, &account, e);
    }
    if !matches!(result, Err(AppError::NeedsAuth(_) | AppError::Offline)) {
        sync::refresh_calendar(&state, &conn, &cal).await;
        data_changed(&app);
    }
    result
}

#[tauri::command]
pub async fn set_calendar_visible(app: AppHandle, state: AppStateRef<'_>, id: String, visible: bool) -> Result<()> {
    state.db.set_calendar_visible(&id, visible)?;
    data_changed(&app);
    // A calendar hidden until now hasn't been kept up to date.
    if visible && !is_local(&state.db.calendar(&id)?) {
        sync::sync_in_background(&app);
    }
    Ok(())
}

#[tauri::command]
pub async fn set_calendar_color(app: AppHandle, state: AppStateRef<'_>, id: String, color: String) -> Result<()> {
    let valid = color.len() == 7 && color.starts_with('#') && color[1..].chars().all(|c| c.is_ascii_hexdigit());
    if !valid {
        return Err(AppError::msg("That isn't a valid color."));
    }
    state.db.set_calendar_color(&id, &color)?;
    data_changed(&app);
    Ok(())
}

#[tauri::command]
pub async fn sync_now(app: AppHandle) -> Result<()> {
    sync::sync_in_background(&app);
    Ok(())
}

#[tauri::command]
pub async fn get_oauth_config(state: AppStateRef<'_>) -> Result<OAuthConfig> {
    state.oauth_config()
}

#[tauri::command]
pub async fn set_oauth_config(state: AppStateRef<'_>, config: OAuthConfig) -> Result<()> {
    state.save_oauth_config(&config)
}

#[tauri::command]
pub async fn connect_oauth(app: AppHandle, state: AppStateRef<'_>, provider: String) -> Result<String> {
    let client = oauth::client_for(&provider, &state.oauth_config()?)?;
    let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel::<()>();
    // Replacing the sender also cancels any sign-in that's still waiting.
    *state.oauth_cancel.lock().unwrap_or_else(|e| e.into_inner()) = Some(cancel_tx);

    let opener = app.clone();
    let tokens = oauth::sign_in(
        &state.http,
        &client,
        move |url| {
            opener
                .opener()
                .open_url(url, None::<&str>)
                .map_err(|e| AppError::msg(format!("Couldn't open your browser: {e}")))
        },
        async move {
            let _ = cancel_rx.await;
        },
    )
    .await?;

    let refresh_token = tokens
        .refresh_token
        .clone()
        .ok_or_else(|| AppError::msg("The provider didn't grant lasting access. Please try again."))?;
    let email = oauth::fetch_email(&state.http, &provider, &tokens.access_token).await?;
    let blob = state.vault.seal(&Secret::Oauth { refresh_token })?;
    let id = state.db.upsert_account(&provider, &email, None, &blob)?;
    let expires = chrono::Utc::now().timestamp() + tokens.expires_in;
    state.tokens.lock().await.insert(id, (tokens.access_token, expires));

    focus_main(&app);
    data_changed(&app);
    sync::sync_in_background(&app);
    Ok(email)
}

#[tauri::command]
pub async fn cancel_oauth(state: AppStateRef<'_>) -> Result<()> {
    if let Some(cancel) = state.oauth_cancel.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = cancel.send(());
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CalDavCredentials {
    server: String,
    username: String,
    password: String,
}

#[tauri::command]
pub async fn connect_caldav(app: AppHandle, state: AppStateRef<'_>, credentials: CalDavCredentials) -> Result<String> {
    let username = credentials.username.trim().to_string();
    if username.is_empty() || credentials.password.is_empty() {
        return Err(AppError::msg("Enter your username and password."));
    }
    let client = state.caldav(&credentials.server, &username, credentials.password.clone())?;
    // Proven against the server first, so a typo never gets saved as an account.
    let calendars = client.calendars().await?;
    let blob = state.vault.seal(&Secret::Password { password: credentials.password })?;
    let server = client.base.to_string();
    let id = state.db.upsert_account(PROVIDER_CALDAV, &username, Some(&server), &blob)?;
    state.db.sync_calendars(&id, &calendars)?;
    data_changed(&app);
    sync::sync_in_background(&app);
    Ok(username)
}

#[tauri::command]
pub async fn remove_account(app: AppHandle, state: AppStateRef<'_>, id: String) -> Result<()> {
    let account = state.db.account(&id)?;
    let secret = state.db.account_secret(&id)?.and_then(|blob| state.vault.open(&blob).ok());
    state.db.delete_account(&id)?;
    state.tokens.lock().await.remove(&id);
    data_changed(&app);
    if let (PROVIDER_GOOGLE, Some(Secret::Oauth { refresh_token })) = (account.provider.as_str(), secret) {
        let http = state.http.clone();
        tauri::async_runtime::spawn(async move { oauth::revoke_google(&http, &refresh_token).await });
    }
    Ok(())
}

/// Event links come from whoever sent the invite, so nothing but web addresses
/// reaches the OS opener. `file:` or custom-protocol links could launch programs.
#[tauri::command]
pub async fn open_url(app: AppHandle, url: String) -> Result<()> {
    let parsed = url::Url::parse(&url)?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(AppError::msg("Only web links can be opened."));
    }
    chat::open_external(&app, parsed.as_str());
    Ok(())
}

// Window operations must stay async: on Windows, a synchronous command that
// creates a webview deadlocks against the main thread.

#[tauri::command]
pub async fn chat_toggle(app: AppHandle) -> Result<()> {
    chat::toggle(&app)
}

#[tauri::command]
pub async fn chat_state(state: State<'_, ChatState>) -> Result<ChatSnapshot> {
    Ok(state.snapshot())
}

#[tauri::command]
pub async fn chat_select(app: AppHandle, site: Site) -> Result<ChatSnapshot> {
    chat::select(&app, site)
}

#[tauri::command]
pub async fn chat_set_collapsed(app: AppHandle, collapsed: bool) -> Result<ChatSnapshot> {
    chat::set_collapsed(&app, collapsed)
}

#[tauri::command]
pub async fn chat_close(app: AppHandle) -> Result<()> {
    chat::close(&app)
}

#[tauri::command]
pub async fn chat_open_external(app: AppHandle) -> Result<()> {
    chat::open_site_externally(&app)
}

#[tauri::command]
pub async fn chat_share_agenda(app: AppHandle) -> Result<()> {
    chat::share_agenda(&app)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db;

    fn draft() -> EventDraft {
        EventDraft {
            calendar_id: db::LOCAL_CALENDAR_ID.into(),
            title: "  Lunch  ".into(),
            all_day: false,
            start: 1000,
            end: 2000,
            location: " Cafe ".into(),
            notes: "note\n\n".into(),
        }
    }

    #[test]
    fn validation_tidies_input() {
        let d = validated(draft()).unwrap();
        assert_eq!(d.title, "Lunch");
        assert_eq!(d.location, "Cafe");
        assert_eq!(d.notes, "note");
    }

    #[test]
    fn an_untitled_event_gets_a_default_title() {
        let d = validated(EventDraft { title: "   ".into(), ..draft() }).unwrap();
        assert_eq!(d.title, "New Event");
    }

    #[test]
    fn events_must_not_end_before_they_start() {
        assert!(validated(EventDraft { start: 2000, end: 1000, ..draft() }).is_err());
        assert!(validated(EventDraft { all_day: true, start: 1000, end: 1000, ..draft() }).is_err());
        assert!(validated(EventDraft { start: 1000, end: 1000, ..draft() }).is_ok());
    }

    #[test]
    fn read_only_calendars_refuse_writes() {
        let state = AppState::new(db::Db::in_memory().unwrap()).unwrap();
        let acct = state.db.upsert_account(PROVIDER_GOOGLE, "a@x.com", None, b"s").unwrap();
        state
            .db
            .sync_calendars(
                &acct,
                &[RemoteCalendar {
                    remote_id: "ro".into(),
                    name: "Holidays".into(),
                    color: None,
                    read_only: true,
                    is_default: false,
                    visible_by_default: true,
                    change_tag: None,
                }],
            )
            .unwrap();
        let id = state.db.calendars_for_account(&acct).unwrap()[0].id.clone();
        assert!(writable_calendar(&state, &id).is_err());
        assert!(writable_calendar(&state, db::LOCAL_CALENDAR_ID).is_ok());
    }

    #[test]
    fn local_events_pick_up_meeting_links() {
        let d = EventDraft { notes: "https://acme.zoom.us/j/5".into(), ..draft() };
        assert_eq!(local_event("x".into(), &d).meeting_url.as_deref(), Some("https://acme.zoom.us/j/5"));
    }
}
