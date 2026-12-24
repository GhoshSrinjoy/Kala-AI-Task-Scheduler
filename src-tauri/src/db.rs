use crate::error::{AppError, Result};
use crate::model::*;
use rusqlite::{params, Connection, OptionalExtension, Row};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

const SCHEMA_VERSION: i32 = 1;

const SCHEMA: &str = "
CREATE TABLE accounts(
  id TEXT PRIMARY KEY,
  provider TEXT NOT NULL,
  label TEXT NOT NULL,
  server_url TEXT,
  status TEXT NOT NULL DEFAULT 'ok',
  last_error TEXT,
  last_sync INTEGER,
  secret BLOB,
  UNIQUE(provider, label, server_url)
);
CREATE TABLE calendars(
  id TEXT PRIMARY KEY,
  account_id TEXT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
  remote_id TEXT NOT NULL,
  name TEXT NOT NULL,
  color TEXT NOT NULL,
  color_override TEXT,
  visible INTEGER NOT NULL DEFAULT 1,
  read_only INTEGER NOT NULL DEFAULT 0,
  is_default INTEGER NOT NULL DEFAULT 0,
  sync_token TEXT,
  UNIQUE(account_id, remote_id)
);
CREATE TABLE events(
  id TEXT PRIMARY KEY,
  calendar_id TEXT NOT NULL REFERENCES calendars(id) ON DELETE CASCADE,
  remote_id TEXT NOT NULL,
  etag TEXT,
  title TEXT NOT NULL,
  all_day INTEGER NOT NULL,
  start_at INTEGER NOT NULL,
  end_at INTEGER NOT NULL,
  location TEXT NOT NULL DEFAULT '',
  notes TEXT NOT NULL DEFAULT '',
  meeting_url TEXT,
  web_url TEXT,
  recurring INTEGER NOT NULL DEFAULT 0,
  attendees TEXT NOT NULL DEFAULT '[]',
  organizer TEXT,
  tentative INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX events_range ON events(start_at, end_at);
CREATE INDEX events_calendar ON events(calendar_id, start_at);
CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
";

/// Colors handed to calendars whose provider doesn't supply one.
const PALETTE: [&str; 8] =
    ["#007aff", "#34c759", "#ff9500", "#af52de", "#ff2d55", "#5ac8fa", "#ffcc00", "#a2845e"];

pub const LOCAL_ACCOUNT_ID: &str = "local";
pub const LOCAL_CALENDAR_ID: &str = "local-personal";

pub struct Db {
    conn: Mutex<Connection>,
}

impl Db {
    /// A file that won't open or migrate is set aside rather than deleted, so
    /// the app still starts and locally-created events can be recovered by hand.
    pub fn open(path: &Path) -> Result<Db> {
        match Self::open_at(path) {
            Ok(db) => Ok(db),
            Err(err) => {
                log::error!("database unusable, setting it aside: {err}");
                let stamp = chrono::Utc::now().format("%Y%m%d%H%M%S");
                let aside = path.with_extension(format!("corrupt-{stamp}.db"));
                if path.exists() {
                    std::fs::rename(path, &aside)
                        .map_err(|e| AppError::msg(format!("Can't move damaged database: {e}")))?;
                }
                // A leftover write-ahead log would otherwise be replayed into
                // the new, empty database and corrupt it.
                for suffix in ["-wal", "-shm"] {
                    let name = |p: &Path| {
                        let mut s = p.as_os_str().to_os_string();
                        s.push(suffix);
                        std::path::PathBuf::from(s)
                    };
                    let _ = std::fs::rename(name(path), name(&aside));
                }
                Self::open_at(path)
            }
        }
    }

    fn open_at(path: &Path) -> Result<Db> {
        Self::prepare(Connection::open(path)?)
    }

    pub fn in_memory() -> Result<Db> {
        Self::prepare(Connection::open_in_memory()?)
    }

    fn prepare(mut conn: Connection) -> Result<Db> {
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;")?;
        let version: i32 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if version < SCHEMA_VERSION {
            let tx = conn.transaction()?;
            tx.execute_batch(SCHEMA)?;
            tx.pragma_update(None, "user_version", SCHEMA_VERSION)?;
            tx.commit()?;
        }
        let db = Db { conn: Mutex::new(conn) };
        db.ensure_local_calendar()?;
        Ok(db)
    }

    fn lock(&self) -> MutexGuard<'_, Connection> {
        // A panic elsewhere can't leave SQLite itself inconsistent, so a
        // poisoned lock is safe to reuse.
        self.conn.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn ensure_local_calendar(&self) -> Result<()> {
        let conn = self.lock();
        conn.execute(
            "INSERT OR IGNORE INTO accounts(id, provider, label) VALUES(?1, ?2, 'On this computer')",
            params![LOCAL_ACCOUNT_ID, PROVIDER_LOCAL],
        )?;
        conn.execute(
            "INSERT OR IGNORE INTO calendars(id, account_id, remote_id, name, color, is_default)
             VALUES(?1, ?2, 'personal', 'Personal', '#007aff', 1)",
            params![LOCAL_CALENDAR_ID, LOCAL_ACCOUNT_ID],
        )?;
        Ok(())
    }

    // ---- accounts ----

    pub fn accounts(&self) -> Result<Vec<Account>> {
        let conn = self.lock();
        let mut stmt = conn.prepare_cached(
            "SELECT id, provider, label, server_url, status, last_error, last_sync
             FROM accounts ORDER BY provider = 'local' DESC, rowid",
        )?;
        let rows = stmt.query_map([], account_from_row)?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn account(&self, id: &str) -> Result<Account> {
        self.lock()
            .query_row(
                "SELECT id, provider, label, server_url, status, last_error, last_sync
                 FROM accounts WHERE id = ?1",
                [id],
                account_from_row,
            )
            .optional()?
            .ok_or(AppError::NotFound)
    }

    /// Signing in to an account we already have refreshes its credentials
    /// rather than adding a duplicate.
    pub fn upsert_account(
        &self,
        provider: &str,
        label: &str,
        server_url: Option<&str>,
        secret: &[u8],
    ) -> Result<String> {
        let conn = self.lock();
        let existing: Option<String> = conn
            .query_row(
                "SELECT id FROM accounts WHERE provider = ?1 AND label = ?2 AND server_url IS ?3",
                params![provider, label, server_url],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(id) = existing {
            conn.execute(
                "UPDATE accounts SET secret = ?2, status = 'ok', last_error = NULL WHERE id = ?1",
                params![id, secret],
            )?;
            return Ok(id);
        }
        let id = uuid::Uuid::new_v4().to_string();
        conn.execute(
            "INSERT INTO accounts(id, provider, label, server_url, secret) VALUES(?1, ?2, ?3, ?4, ?5)",
            params![id, provider, label, server_url, secret],
        )?;
        Ok(id)
    }

    pub fn account_secret(&self, id: &str) -> Result<Option<Vec<u8>>> {
        Ok(self
            .lock()
            .query_row("SELECT secret FROM accounts WHERE id = ?1", [id], |r| r.get(0))
            .optional()?
            .flatten())
    }

    pub fn set_account_secret(&self, id: &str, secret: &[u8]) -> Result<()> {
        self.lock().execute("UPDATE accounts SET secret = ?2 WHERE id = ?1", params![id, secret])?;
        Ok(())
    }

    pub fn set_account_status(&self, id: &str, status: &str, error: Option<&str>, synced_at: Option<i64>) -> Result<()> {
        self.lock().execute(
            "UPDATE accounts SET status = ?2, last_error = ?3, last_sync = COALESCE(?4, last_sync) WHERE id = ?1",
            params![id, status, error, synced_at],
        )?;
        Ok(())
    }

    pub fn delete_account(&self, id: &str) -> Result<()> {
        if id == LOCAL_ACCOUNT_ID {
            return Err(AppError::msg("The local calendar can't be removed."));
        }
        self.lock().execute("DELETE FROM accounts WHERE id = ?1", [id])?;
        Ok(())
    }

    // ---- calendars ----

    pub fn calendars(&self) -> Result<Vec<Calendar>> {
        let conn = self.lock();
        let mut stmt = conn.prepare_cached(&format!("{CALENDAR_SELECT} ORDER BY is_default DESC, name COLLATE NOCASE"))?;
        let rows = stmt.query_map([], calendar_from_row)?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn calendar(&self, id: &str) -> Result<Calendar> {
        self.lock()
            .query_row(&format!("{CALENDAR_SELECT} WHERE id = ?1"), [id], calendar_from_row)
            .optional()?
            .ok_or(AppError::NotFound)
    }

    pub fn calendars_for_account(&self, account_id: &str) -> Result<Vec<Calendar>> {
        let conn = self.lock();
        let mut stmt = conn.prepare_cached(&format!("{CALENDAR_SELECT} WHERE account_id = ?1"))?;
        let rows = stmt.query_map([account_id], calendar_from_row)?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Mirrors the provider's calendar list, keeping the user's visibility and
    /// color choices. Calendars the provider dropped go, along with their events.
    pub fn sync_calendars(&self, account_id: &str, remote: &[RemoteCalendar]) -> Result<()> {
        let mut conn = self.lock();
        let tx = conn.transaction()?;
        let taken: i64 = tx.query_row(
            "SELECT COUNT(*) FROM calendars WHERE account_id = ?1",
            [account_id],
            |r| r.get(0),
        )?;
        for (i, cal) in remote.iter().enumerate() {
            let fallback = PALETTE[(taken as usize + i) % PALETTE.len()];
            tx.execute(
                "INSERT INTO calendars(id, account_id, remote_id, name, color, visible, read_only, is_default)
                 VALUES(?1, ?2, ?3, ?4, COALESCE(?5, ?6), ?7, ?8, ?9)
                 ON CONFLICT(account_id, remote_id) DO UPDATE SET
                   name = excluded.name,
                   color = COALESCE(?5, calendars.color),
                   read_only = excluded.read_only,
                   is_default = excluded.is_default",
                params![
                    uuid::Uuid::new_v4().to_string(),
                    account_id,
                    cal.remote_id,
                    cal.name,
                    cal.color,
                    fallback,
                    cal.visible_by_default,
                    cal.read_only,
                    cal.is_default,
                ],
            )?;
        }
        let existing: Vec<(String, String)> = {
            let mut stmt = tx.prepare("SELECT id, remote_id FROM calendars WHERE account_id = ?1")?;
            let rows = stmt.query_map([account_id], |r| Ok((r.get(0)?, r.get(1)?)))?;
            rows.collect::<std::result::Result<_, _>>()?
        };
        for (id, remote_id) in existing {
            if !remote.iter().any(|c| c.remote_id == remote_id) {
                tx.execute("DELETE FROM calendars WHERE id = ?1", [id])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn set_calendar_visible(&self, id: &str, visible: bool) -> Result<()> {
        self.lock().execute("UPDATE calendars SET visible = ?2 WHERE id = ?1", params![id, visible])?;
        Ok(())
    }

    pub fn set_calendar_color(&self, id: &str, color: &str) -> Result<()> {
        self.lock().execute("UPDATE calendars SET color_override = ?2 WHERE id = ?1", params![id, color])?;
        Ok(())
    }

    pub fn set_calendar_sync_token(&self, id: &str, token: Option<&str>) -> Result<()> {
        self.lock().execute("UPDATE calendars SET sync_token = ?2 WHERE id = ?1", params![id, token])?;
        Ok(())
    }

    // ---- events ----

    pub fn events_in_range(&self, from: i64, to: i64) -> Result<Vec<Event>> {
        let conn = self.lock();
        let mut stmt = conn.prepare_cached(&format!(
            "SELECT {EVENT_COLS} FROM events e JOIN calendars c ON c.id = e.calendar_id
             WHERE c.visible = 1 AND e.start_at < ?2 AND e.end_at >= ?1
             ORDER BY e.start_at, e.end_at DESC"
        ))?;
        let rows = stmt.query_map(params![from, to], event_from_row)?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn search(&self, query: &str, limit: i64) -> Result<Vec<Event>> {
        let escaped = query.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_");
        let pattern = format!("%{escaped}%");
        let conn = self.lock();
        let mut stmt = conn.prepare_cached(&format!(
            "SELECT {EVENT_COLS} FROM events e JOIN calendars c ON c.id = e.calendar_id
             WHERE c.visible = 1 AND (
               e.title LIKE ?1 ESCAPE '\\' OR e.location LIKE ?1 ESCAPE '\\' OR e.notes LIKE ?1 ESCAPE '\\'
             )
             ORDER BY e.start_at DESC LIMIT ?2"
        ))?;
        let rows = stmt.query_map(params![pattern, limit], event_from_row)?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn event(&self, id: &str) -> Result<Event> {
        self.lock()
            .query_row(&format!("SELECT {EVENT_COLS} FROM events e WHERE e.id = ?1"), [id], event_from_row)
            .optional()?
            .ok_or(AppError::NotFound)
    }

    /// Atomically replaces everything in the window, so the UI never reads a
    /// half-synced calendar. A failed fetch never reaches here, which is what
    /// keeps a network error from wiping the cache.
    pub fn replace_events(&self, calendar_id: &str, from: i64, to: i64, events: &[RemoteEvent]) -> Result<()> {
        let mut conn = self.lock();
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM events WHERE calendar_id = ?1 AND start_at < ?3 AND end_at >= ?2",
            params![calendar_id, from, to],
        )?;
        {
            let mut stmt = tx.prepare_cached(INSERT_EVENT)?;
            for ev in events {
                insert_event(&mut stmt, calendar_id, ev)?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn put_event(&self, calendar_id: &str, ev: &RemoteEvent) -> Result<()> {
        let conn = self.lock();
        let mut stmt = conn.prepare_cached(INSERT_EVENT)?;
        insert_event(&mut stmt, calendar_id, ev)
    }

    pub fn delete_event(&self, id: &str) -> Result<()> {
        self.lock().execute("DELETE FROM events WHERE id = ?1", [id])?;
        Ok(())
    }

    // ---- settings ----

    pub fn setting(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .lock()
            .query_row("SELECT value FROM settings WHERE key = ?1", [key], |r| r.get(0))
            .optional()?)
    }

    pub fn set_setting(&self, key: &str, value: &str) -> Result<()> {
        self.lock().execute(
            "INSERT INTO settings(key, value) VALUES(?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }
}

const CALENDAR_SELECT: &str = "SELECT id, account_id, remote_id, name, COALESCE(color_override, color),
    visible, read_only, is_default, sync_token FROM calendars";

const EVENT_COLS: &str = "e.id, e.calendar_id, e.remote_id, e.etag, e.title, e.all_day, e.start_at, e.end_at,
    e.location, e.notes, e.meeting_url, e.web_url, e.recurring, e.attendees, e.organizer, e.tentative";

const INSERT_EVENT: &str = "INSERT OR REPLACE INTO events(id, calendar_id, remote_id, etag, title, all_day,
    start_at, end_at, location, notes, meeting_url, web_url, recurring, attendees, organizer, tentative)
    VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)";

fn insert_event(stmt: &mut rusqlite::CachedStatement<'_>, calendar_id: &str, ev: &RemoteEvent) -> Result<()> {
    let attendees = serde_json::to_string(&ev.attendees).unwrap_or_else(|_| "[]".into());
    stmt.execute(params![
        event_id(calendar_id, &ev.remote_id),
        calendar_id,
        ev.remote_id,
        ev.etag,
        ev.title,
        ev.all_day,
        ev.start,
        ev.end,
        ev.location,
        ev.notes,
        ev.meeting_url,
        ev.web_url,
        ev.recurring,
        attendees,
        ev.organizer,
        ev.tentative,
    ])?;
    Ok(())
}

pub fn event_id(calendar_id: &str, remote_id: &str) -> String {
    format!("{calendar_id}/{remote_id}")
}

fn account_from_row(r: &Row<'_>) -> rusqlite::Result<Account> {
    Ok(Account {
        id: r.get(0)?,
        provider: r.get(1)?,
        label: r.get(2)?,
        server_url: r.get(3)?,
        status: r.get(4)?,
        last_error: r.get(5)?,
        last_sync: r.get(6)?,
    })
}

fn calendar_from_row(r: &Row<'_>) -> rusqlite::Result<Calendar> {
    Ok(Calendar {
        id: r.get(0)?,
        account_id: r.get(1)?,
        remote_id: r.get(2)?,
        name: r.get(3)?,
        color: r.get(4)?,
        visible: r.get(5)?,
        read_only: r.get(6)?,
        is_default: r.get(7)?,
        sync_token: r.get(8)?,
    })
}

fn event_from_row(r: &Row<'_>) -> rusqlite::Result<Event> {
    let attendees: String = r.get(13)?;
    Ok(Event {
        id: r.get(0)?,
        calendar_id: r.get(1)?,
        remote_id: r.get(2)?,
        etag: r.get(3)?,
        title: r.get(4)?,
        all_day: r.get(5)?,
        start: r.get(6)?,
        end: r.get(7)?,
        location: r.get(8)?,
        notes: r.get(9)?,
        meeting_url: r.get(10)?,
        web_url: r.get(11)?,
        recurring: r.get(12)?,
        attendees: serde_json::from_str(&attendees).unwrap_or_default(),
        organizer: r.get(14)?,
        tentative: r.get(15)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn remote_cal(id: &str, color: Option<&str>) -> RemoteCalendar {
        RemoteCalendar {
            remote_id: id.into(),
            name: id.into(),
            color: color.map(Into::into),
            read_only: false,
            is_default: false,
            visible_by_default: true,
            change_tag: None,
        }
    }

    fn ev(id: &str, start: i64, end: i64) -> RemoteEvent {
        RemoteEvent { remote_id: id.into(), title: id.into(), start, end, ..Default::default() }
    }

    fn cal_id(db: &Db, account: &str, remote: &str) -> String {
        db.calendars_for_account(account).unwrap().into_iter().find(|c| c.remote_id == remote).unwrap().id
    }

    #[test]
    fn local_calendar_exists_on_first_run_and_cannot_be_removed() {
        let db = Db::in_memory().unwrap();
        assert_eq!(db.calendar(LOCAL_CALENDAR_ID).unwrap().name, "Personal");
        assert!(db.delete_account(LOCAL_ACCOUNT_ID).is_err());
    }

    #[test]
    fn signing_in_twice_updates_rather_than_duplicates() {
        let db = Db::in_memory().unwrap();
        let a = db.upsert_account(PROVIDER_GOOGLE, "me@x.com", None, b"one").unwrap();
        let b = db.upsert_account(PROVIDER_GOOGLE, "me@x.com", None, b"two").unwrap();
        assert_eq!(a, b);
        assert_eq!(db.account_secret(&a).unwrap().unwrap(), b"two");
    }

    #[test]
    fn two_google_accounts_stay_separate() {
        let db = Db::in_memory().unwrap();
        let a = db.upsert_account(PROVIDER_GOOGLE, "a@x.com", None, b"1").unwrap();
        let b = db.upsert_account(PROVIDER_GOOGLE, "b@x.com", None, b"2").unwrap();
        assert_ne!(a, b);
    }

    #[test]
    fn sync_keeps_user_choices_and_drops_removed_calendars() {
        let db = Db::in_memory().unwrap();
        let acct = db.upsert_account(PROVIDER_GOOGLE, "me@x.com", None, b"s").unwrap();
        db.sync_calendars(&acct, &[remote_cal("work", Some("#111111")), remote_cal("old", None)]).unwrap();
        let work = cal_id(&db, &acct, "work");
        db.set_calendar_visible(&work, false).unwrap();
        db.set_calendar_color(&work, "#abcdef").unwrap();
        db.put_event(&cal_id(&db, &acct, "old"), &ev("gone", 0, 10)).unwrap();

        db.sync_calendars(&acct, &[remote_cal("work", Some("#222222"))]).unwrap();

        let cals = db.calendars_for_account(&acct).unwrap();
        assert_eq!(cals.len(), 1);
        assert!(!cals[0].visible);
        assert_eq!(cals[0].color, "#abcdef");
        // The dropped calendar's events went with it.
        assert_eq!(db.events_in_range(0, 100).unwrap().len(), 0);
    }

    #[test]
    fn replace_only_touches_the_window_and_the_calendar() {
        let db = Db::in_memory().unwrap();
        let cal = LOCAL_CALENDAR_ID;
        db.put_event(cal, &ev("past", 10, 20)).unwrap();
        db.put_event(cal, &ev("stale", 110, 120)).unwrap();
        db.replace_events(cal, 100, 200, &[ev("fresh", 150, 160)]).unwrap();
        let titles: Vec<_> = db.events_in_range(0, 300).unwrap().into_iter().map(|e| e.title).collect();
        assert_eq!(titles, ["past", "fresh"]);
    }

    #[test]
    fn range_query_finds_events_overlapping_the_edges_and_hides_invisible_calendars() {
        let db = Db::in_memory().unwrap();
        db.put_event(LOCAL_CALENDAR_ID, &ev("spans", 50, 150)).unwrap();
        assert_eq!(db.events_in_range(100, 200).unwrap().len(), 1);
        assert_eq!(db.events_in_range(151, 200).unwrap().len(), 0);
        db.set_calendar_visible(LOCAL_CALENDAR_ID, false).unwrap();
        assert_eq!(db.events_in_range(100, 200).unwrap().len(), 0);
    }

    #[test]
    fn search_treats_wildcards_literally() {
        let db = Db::in_memory().unwrap();
        db.put_event(LOCAL_CALENDAR_ID, &ev("100% review", 0, 1)).unwrap();
        db.put_event(LOCAL_CALENDAR_ID, &ev("Other", 0, 1)).unwrap();
        assert_eq!(db.search("100%", 10).unwrap().len(), 1);
        assert_eq!(db.search("%", 10).unwrap().len(), 1);
        assert_eq!(db.search("review", 10).unwrap().len(), 1);
    }

    #[test]
    fn unreadable_database_is_set_aside_not_fatal() {
        let dir = std::env::temp_dir().join(format!("kala-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("kala.db");
        std::fs::write(&path, b"this is not a sqlite database, just some junk bytes").unwrap();
        std::fs::write(dir.join("kala.db-wal"), b"stale log").unwrap();

        let db = Db::open(&path).unwrap();
        assert_eq!(db.calendar(LOCAL_CALENDAR_ID).unwrap().name, "Personal");
        drop(db);
        let names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(names.iter().any(|n| n.contains("corrupt") && n.ends_with(".db")), "{names:?}");
        assert!(!names.iter().any(|n| n == "kala.db-wal"), "{names:?}");

        // The replacement really works and survives reopening.
        let db = Db::open(&path).unwrap();
        db.put_event(LOCAL_CALENDAR_ID, &ev("after recovery", 0, 10)).unwrap();
        drop(db);
        assert_eq!(Db::open(&path).unwrap().events_in_range(0, 100).unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
