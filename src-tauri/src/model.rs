use serde::{Deserialize, Serialize};

pub const PROVIDER_LOCAL: &str = "local";
pub const PROVIDER_GOOGLE: &str = "google";
pub const PROVIDER_MICROSOFT: &str = "microsoft";
pub const PROVIDER_CALDAV: &str = "caldav";

pub const STATUS_OK: &str = "ok";
pub const STATUS_NEEDS_AUTH: &str = "needs_auth";
pub const STATUS_OFFLINE: &str = "offline";
pub const STATUS_ERROR: &str = "error";

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Account {
    pub id: String,
    pub provider: String,
    pub label: String,
    pub server_url: Option<String>,
    pub status: String,
    pub last_error: Option<String>,
    pub last_sync: Option<i64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Calendar {
    pub id: String,
    pub account_id: String,
    pub remote_id: String,
    pub name: String,
    pub color: String,
    pub visible: bool,
    pub read_only: bool,
    pub is_default: bool,
    #[serde(skip)]
    pub sync_token: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Attendee {
    pub name: Option<String>,
    pub email: Option<String>,
    pub status: Option<String>,
}

/// Timed events carry real instants. All-day events carry UTC midnights with an
/// exclusive end, so the date never shifts when viewed from another time zone.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Event {
    pub id: String,
    pub calendar_id: String,
    #[serde(skip)]
    pub remote_id: String,
    #[serde(skip)]
    pub etag: Option<String>,
    pub title: String,
    pub all_day: bool,
    pub start: i64,
    pub end: i64,
    pub location: String,
    pub notes: String,
    pub meeting_url: Option<String>,
    pub web_url: Option<String>,
    pub recurring: bool,
    pub attendees: Vec<Attendee>,
    pub organizer: Option<String>,
    pub tentative: bool,
}

/// An event as reported by a provider, before it has a local id.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RemoteEvent {
    pub remote_id: String,
    pub etag: Option<String>,
    pub title: String,
    pub all_day: bool,
    pub start: i64,
    pub end: i64,
    pub location: String,
    pub notes: String,
    pub meeting_url: Option<String>,
    pub web_url: Option<String>,
    pub recurring: bool,
    pub attendees: Vec<Attendee>,
    pub organizer: Option<String>,
    pub tentative: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RemoteCalendar {
    pub remote_id: String,
    pub name: String,
    pub color: Option<String>,
    pub read_only: bool,
    pub is_default: bool,
    pub visible_by_default: bool,
    /// Opaque change marker (CalDAV ctag). None if the provider has no such thing.
    pub change_tag: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EventDraft {
    pub calendar_id: String,
    pub title: String,
    pub all_day: bool,
    pub start: i64,
    pub end: i64,
    pub location: String,
    pub notes: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct When {
    pub all_day: bool,
    pub start: i64,
    pub end: i64,
}

/// Only the fields the user actually changed. Sending untouched fields back
/// would flatten server-side rich text, such as the join details in a Teams
/// invite, into our plain-text copy.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EventPatch {
    pub title: Option<String>,
    pub location: Option<String>,
    pub notes: Option<String>,
    pub when: Option<When>,
}

impl EventPatch {
    pub fn between(existing: &Event, draft: &EventDraft) -> Self {
        let when = When { all_day: draft.all_day, start: draft.start, end: draft.end };
        let same_when =
            existing.all_day == draft.all_day && existing.start == draft.start && existing.end == draft.end;
        EventPatch {
            title: (existing.title != draft.title).then(|| draft.title.clone()),
            location: (existing.location != draft.location).then(|| draft.location.clone()),
            notes: (existing.notes != draft.notes).then(|| draft.notes.clone()),
            when: (!same_when).then_some(when),
        }
    }

    pub fn is_empty(&self) -> bool {
        *self == EventPatch::default()
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AppSnapshot {
    pub accounts: Vec<Account>,
    pub calendars: Vec<Calendar>,
    pub syncing: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct OAuthConfig {
    pub google_client_id: String,
    pub google_client_secret: String,
    pub microsoft_client_id: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn existing() -> Event {
        Event {
            id: "1".into(),
            calendar_id: "c".into(),
            remote_id: "r".into(),
            etag: None,
            title: "Standup".into(),
            all_day: false,
            start: 1000,
            end: 2000,
            location: "Room".into(),
            notes: "Join here".into(),
            meeting_url: None,
            web_url: None,
            recurring: false,
            attendees: vec![],
            organizer: None,
            tentative: false,
        }
    }

    fn draft() -> EventDraft {
        EventDraft {
            calendar_id: "c".into(),
            title: "Standup".into(),
            all_day: false,
            start: 1000,
            end: 2000,
            location: "Room".into(),
            notes: "Join here".into(),
        }
    }

    #[test]
    fn untouched_draft_produces_an_empty_patch() {
        assert!(EventPatch::between(&existing(), &draft()).is_empty());
    }

    #[test]
    fn patch_leaves_unchanged_notes_alone() {
        let patch = EventPatch::between(&existing(), &EventDraft { title: "Sync".into(), ..draft() });
        assert_eq!(patch.title.as_deref(), Some("Sync"));
        assert_eq!(patch.notes, None);
        assert_eq!(patch.when, None);
    }

    #[test]
    fn patch_can_clear_a_field() {
        let patch = EventPatch::between(&existing(), &EventDraft { location: String::new(), ..draft() });
        assert_eq!(patch.location.as_deref(), Some(""));
    }

    #[test]
    fn toggling_all_day_counts_as_a_time_change() {
        let patch = EventPatch::between(&existing(), &EventDraft { all_day: true, ..draft() });
        assert!(patch.when.unwrap().all_day);
    }
}
