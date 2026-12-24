use super::{check_api, date_to_ms, sane_end, send, tolerant_items, utc_midnight_date, EventRef, NewEvent};
use crate::error::{AppError, Result};
use crate::model::{Attendee, EventPatch, RemoteCalendar, RemoteEvent, When};
use crate::text::{find_meeting_url, html_to_text};
use chrono::{DateTime, SecondsFormat, Utc};
use serde::Deserialize;
use serde_json::{json, Map, Value};

pub const BASE: &str = "https://www.googleapis.com/calendar/v3";
const SERVICE: &str = "Google";
const EVENT_FIELDS: &str = "nextPageToken,items(id,etag,status,summary,description,location,start,end,\
hangoutLink,conferenceData(entryPoints(entryPointType,uri)),htmlLink,attendees(displayName,email,responseStatus),\
organizer(displayName,email),recurringEventId,eventType)";

pub struct Google {
    pub http: reqwest::Client,
    pub token: String,
    pub base: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Page {
    #[serde(default)]
    items: Vec<Value>,
    next_page_token: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CalendarItem {
    id: String,
    summary: Option<String>,
    summary_override: Option<String>,
    background_color: Option<String>,
    access_role: Option<String>,
    #[serde(default)]
    primary: bool,
    #[serde(default)]
    selected: bool,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct Time {
    date_time: Option<String>,
    date: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct Person {
    display_name: Option<String>,
    email: Option<String>,
    response_status: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct EntryPoint {
    entry_point_type: Option<String>,
    uri: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct ConferenceData {
    #[serde(default)]
    entry_points: Vec<EntryPoint>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct EventItem {
    id: String,
    etag: Option<String>,
    status: Option<String>,
    summary: Option<String>,
    description: Option<String>,
    location: Option<String>,
    start: Option<Time>,
    end: Option<Time>,
    hangout_link: Option<String>,
    conference_data: Option<ConferenceData>,
    html_link: Option<String>,
    #[serde(default)]
    attendees: Vec<Person>,
    organizer: Option<Person>,
    recurring_event_id: Option<String>,
    event_type: Option<String>,
}

fn time_to_ms(t: &Time) -> Option<(i64, bool)> {
    if let Some(dt) = &t.date_time {
        return DateTime::parse_from_rfc3339(dt).ok().map(|d| (d.timestamp_millis(), false));
    }
    t.date.as_deref().and_then(date_to_ms).map(|ms| (ms, true))
}

fn map_event(item: EventItem) -> Option<RemoteEvent> {
    if item.status.as_deref() == Some("cancelled") {
        return None;
    }
    // These are status markers, not meetings. They would otherwise blanket every day.
    if matches!(item.event_type.as_deref(), Some("workingLocation")) {
        return None;
    }
    let (start, all_day) = time_to_ms(item.start.as_ref()?)?;
    let (end, _) = time_to_ms(item.end.as_ref()?)?;
    let notes = html_to_text(item.description.as_deref().unwrap_or(""));
    let location = item.location.unwrap_or_default();
    let conference = item
        .conference_data
        .unwrap_or_default()
        .entry_points
        .into_iter()
        .find(|e| e.entry_point_type.as_deref() == Some("video"))
        .and_then(|e| e.uri);
    let meeting_url = item
        .hangout_link
        .or(conference)
        .filter(|u| u.starts_with("https://"))
        .or_else(|| find_meeting_url(&[&location, &notes]));
    Some(RemoteEvent {
        remote_id: item.id,
        etag: item.etag,
        // Private events on someone else's shared calendar arrive with no title.
        title: item.summary.filter(|s| !s.is_empty()).unwrap_or_else(|| "Busy".into()),
        all_day,
        start,
        end: sane_end(start, end),
        location,
        notes,
        meeting_url,
        web_url: item.html_link,
        recurring: item.recurring_event_id.is_some(),
        attendees: item
            .attendees
            .into_iter()
            .map(|p| Attendee { name: p.display_name, email: p.email, status: p.response_status })
            .collect(),
        organizer: item.organizer.and_then(|o| o.display_name.or(o.email)),
        tentative: item.status.as_deref() == Some("tentative"),
    })
}

fn rfc3339(ms: i64) -> String {
    DateTime::<Utc>::from_timestamp_millis(ms).unwrap_or_default().to_rfc3339_opts(SecondsFormat::Secs, true)
}

/// The null is deliberate: PATCH merges, so switching between timed and all-day
/// has to clear the other form explicitly.
fn time_json(ms: i64, all_day: bool) -> Value {
    if all_day {
        json!({ "date": utc_midnight_date(ms), "dateTime": Value::Null })
    } else {
        json!({ "dateTime": rfc3339(ms), "date": Value::Null })
    }
}

fn apply_when(body: &mut Map<String, Value>, when: When) {
    body.insert("start".into(), time_json(when.start, when.all_day));
    body.insert("end".into(), time_json(when.end, when.all_day));
}

fn patch_body(patch: &EventPatch) -> Value {
    let mut body = Map::new();
    if let Some(v) = &patch.title {
        body.insert("summary".into(), json!(v));
    }
    if let Some(v) = &patch.location {
        body.insert("location".into(), json!(v));
    }
    if let Some(v) = &patch.notes {
        body.insert("description".into(), json!(v));
    }
    if let Some(when) = patch.when {
        apply_when(&mut body, when);
    }
    Value::Object(body)
}

fn create_body(event: &NewEvent) -> Value {
    let mut body = Map::new();
    body.insert("summary".into(), json!(event.title));
    if !event.location.is_empty() {
        body.insert("location".into(), json!(event.location));
    }
    if !event.notes.is_empty() {
        body.insert("description".into(), json!(event.notes));
    }
    apply_when(&mut body, event.when);
    Value::Object(body)
}

fn notify_param(has_attendees: bool) -> &'static str {
    if has_attendees { "all" } else { "none" }
}

impl Google {
    fn url(&self, segments: &[&str]) -> Result<url::Url> {
        let mut url = url::Url::parse(&self.base)?;
        url.path_segments_mut()
            .map_err(|_| AppError::msg("Invalid Google API address."))?
            .extend(segments);
        Ok(url)
    }

    pub async fn calendars(&self) -> Result<Vec<RemoteCalendar>> {
        let url = self.url(&["users", "me", "calendarList"])?;
        let mut out = vec![];
        let mut page_token: Option<String> = None;
        loop {
            let resp = send(|| {
                let mut r = self.http.get(url.clone()).bearer_auth(&self.token).query(&[("maxResults", "250")]);
                if let Some(t) = &page_token {
                    r = r.query(&[("pageToken", t)]);
                }
                r
            })
            .await?;
            let page: Page = check_api(resp, SERVICE).await?.json().await?;
            for item in tolerant_items::<CalendarItem>(page.items) {
                let role = item.access_role.as_deref().unwrap_or("reader");
                out.push(RemoteCalendar {
                    name: item.summary_override.or(item.summary).unwrap_or_else(|| item.id.clone()),
                    color: item.background_color,
                    read_only: !matches!(role, "owner" | "writer"),
                    is_default: item.primary,
                    visible_by_default: item.selected || item.primary,
                    change_tag: None,
                    remote_id: item.id,
                });
            }
            match page.next_page_token {
                Some(t) => page_token = Some(t),
                None => return Ok(out),
            }
        }
    }

    pub async fn events(&self, calendar: &str, from: i64, to: i64) -> Result<Vec<RemoteEvent>> {
        let url = self.url(&["calendars", calendar, "events"])?;
        let (time_min, time_max) = (rfc3339(from), rfc3339(to));
        let mut out = vec![];
        let mut page_token: Option<String> = None;
        loop {
            let resp = send(|| {
                let mut r = self.http.get(url.clone()).bearer_auth(&self.token).query(&[
                    ("singleEvents", "true"),
                    ("maxResults", "2500"),
                    ("timeMin", time_min.as_str()),
                    ("timeMax", time_max.as_str()),
                    ("fields", EVENT_FIELDS),
                ]);
                if let Some(t) = &page_token {
                    r = r.query(&[("pageToken", t)]);
                }
                r
            })
            .await?;
            let page: Page = check_api(resp, SERVICE).await?.json().await?;
            out.extend(tolerant_items::<EventItem>(page.items).into_iter().filter_map(map_event));
            match page.next_page_token {
                Some(t) => page_token = Some(t),
                None => return Ok(out),
            }
        }
    }

    pub async fn create(&self, calendar: &str, event: &NewEvent) -> Result<()> {
        let url = self.url(&["calendars", calendar, "events"])?;
        let body = create_body(event);
        let resp = self.http.post(url).bearer_auth(&self.token).json(&body).send().await?;
        check_api(resp, SERVICE).await?;
        Ok(())
    }

    pub async fn update(&self, calendar: &str, event: &EventRef<'_>, patch: &EventPatch) -> Result<()> {
        let url = self.url(&["calendars", calendar, "events", event.remote_id])?;
        let mut req = self
            .http
            .patch(url)
            .bearer_auth(&self.token)
            .query(&[("sendUpdates", notify_param(event.has_attendees))])
            .json(&patch_body(patch));
        if let Some(etag) = event.etag {
            req = req.header(reqwest::header::IF_MATCH, etag);
        }
        check_api(req.send().await?, SERVICE).await?;
        Ok(())
    }

    pub async fn delete(&self, calendar: &str, event: &EventRef<'_>) -> Result<()> {
        let url = self.url(&["calendars", calendar, "events", event.remote_id])?;
        let resp = self
            .http
            .delete(url)
            .bearer_auth(&self.token)
            .query(&[("sendUpdates", notify_param(event.has_attendees))])
            .send()
            .await?;
        match check_api(resp, SERVICE).await {
            Ok(_) | Err(AppError::NotFound) => Ok(()),
            Err(e) => Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::mock;

    fn map(v: Value) -> Option<RemoteEvent> {
        map_event(serde_json::from_value(v).unwrap())
    }

    #[test]
    fn maps_a_timed_meeting_with_offset_times() {
        let ev = map(json!({
            "id": "abc_20261102T090000Z", "etag": "\"123\"", "status": "confirmed",
            "summary": "Standup",
            "description": "Agenda<br><a href=\"https://x.com/doc\">doc</a>",
            "location": "Room 1",
            "start": {"dateTime": "2026-11-02T10:00:00+01:00"},
            "end": {"dateTime": "2026-11-02T10:30:00+01:00"},
            "hangoutLink": "https://meet.google.com/abc",
            "htmlLink": "https://calendar.google.com/event?eid=x",
            "recurringEventId": "abc",
            "attendees": [{"email": "a@x.com", "responseStatus": "accepted", "displayName": "Ann"}],
            "organizer": {"email": "o@x.com"}
        }))
        .unwrap();
        assert_eq!(ev.start, 1_793_610_000_000); // 2026-11-02T09:00:00Z
        assert_eq!(ev.end - ev.start, 1_800_000);
        assert!(!ev.all_day);
        assert!(ev.recurring);
        assert_eq!(ev.notes, "Agenda\ndoc (https://x.com/doc)");
        assert_eq!(ev.meeting_url.as_deref(), Some("https://meet.google.com/abc"));
        assert_eq!(ev.attendees[0].name.as_deref(), Some("Ann"));
        assert_eq!(ev.organizer.as_deref(), Some("o@x.com"));
    }

    #[test]
    fn maps_an_all_day_event_with_exclusive_end() {
        let ev = map(json!({"id":"a","start":{"date":"2026-11-02"},"end":{"date":"2026-11-03"},"summary":"Off"})).unwrap();
        assert!(ev.all_day);
        assert_eq!(utc_midnight_date(ev.start), "2026-11-02");
        assert_eq!(utc_midnight_date(ev.end), "2026-11-03");
    }

    #[test]
    fn skips_cancelled_and_working_location_entries() {
        assert!(map(json!({"id":"a","status":"cancelled"})).is_none());
        assert!(map(json!({"id":"a","eventType":"workingLocation","start":{"date":"2026-11-02"},"end":{"date":"2026-11-03"}})).is_none());
    }

    #[test]
    fn private_event_without_a_title_reads_as_busy() {
        let ev = map(json!({"id":"a","start":{"date":"2026-11-02"},"end":{"date":"2026-11-03"}})).unwrap();
        assert_eq!(ev.title, "Busy");
    }

    #[test]
    fn video_entry_point_is_used_and_phone_entries_are_ignored() {
        let ev = map(json!({
            "id":"a","start":{"date":"2026-11-02"},"end":{"date":"2026-11-03"},
            "conferenceData":{"entryPoints":[
                {"entryPointType":"phone","uri":"tel:+1"},
                {"entryPointType":"video","uri":"https://acme.zoom.us/j/9"}
            ]}
        }))
        .unwrap();
        assert_eq!(ev.meeting_url.as_deref(), Some("https://acme.zoom.us/j/9"));
    }

    #[test]
    fn a_non_https_conference_link_is_not_offered_as_a_join_button() {
        let ev = map(json!({
            "id":"a","start":{"date":"2026-11-02"},"end":{"date":"2026-11-03"},
            "hangoutLink":"javascript:alert(1)"
        }))
        .unwrap();
        assert_eq!(ev.meeting_url, None);
    }

    #[test]
    fn patch_only_contains_what_changed() {
        let body = patch_body(&EventPatch { title: Some("New".into()), ..Default::default() });
        assert_eq!(body, json!({"summary": "New"}));
    }

    #[test]
    fn switching_to_all_day_clears_the_timed_form() {
        let when = When { all_day: true, start: date_to_ms("2026-11-02").unwrap(), end: date_to_ms("2026-11-03").unwrap() };
        let body = patch_body(&EventPatch { when: Some(when), ..Default::default() });
        assert_eq!(body["start"], json!({"date":"2026-11-02","dateTime":null}));
        assert_eq!(body["end"], json!({"date":"2026-11-03","dateTime":null}));
    }

    #[test]
    fn create_body_omits_empty_fields_and_uses_utc_times() {
        let body = create_body(&NewEvent {
            title: "T".into(),
            location: String::new(),
            notes: String::new(),
            when: When { all_day: false, start: 1_793_610_000_000, end: 1_793_611_800_000 },
        });
        assert!(body.get("location").is_none());
        assert_eq!(body["start"]["dateTime"], "2026-11-02T09:00:00Z");
    }

    #[test]
    fn calendar_ids_with_special_characters_are_path_encoded() {
        let g = Google { http: reqwest::Client::new(), token: String::new(), base: BASE.into() };
        let url = g.url(&["calendars", "a/b#c@group.calendar.google.com", "events"]).unwrap();
        assert!(url.as_str().contains("a%2Fb%23c@group.calendar.google.com/events"));
    }

    fn all_day(id: &str) -> Value {
        json!({"id": id, "start": {"date": "2026-11-02"}, "end": {"date": "2026-11-03"}})
    }

    fn client(mock: &mock::Mock) -> Google {
        Google { http: reqwest::Client::new(), token: "tok".into(), base: mock.base.clone() }
    }

    fn reference(remote_id: &str, has_attendees: bool) -> EventRef<'_> {
        EventRef { remote_id, etag: Some("\"e1\""), has_attendees }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn events_follow_every_page_and_ask_for_expanded_occurrences() {
        let mock = mock::serve(vec![
            (200, json!({"items": [all_day("a")], "nextPageToken": "p2"}).to_string()),
            (200, json!({"items": [all_day("b")]}).to_string()),
        ])
        .await;
        let events = client(&mock).events("me@x.com", 0, 1000).await.unwrap();
        assert_eq!(events.iter().map(|e| e.remote_id.as_str()).collect::<Vec<_>>(), ["a", "b"]);

        let seen = mock.seen();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].header("authorization"), ["Bearer tok"]);
        assert!(seen[0].target.contains("/calendars/me@x.com/events?"), "{}", seen[0].target);
        assert!(seen[0].target.contains("singleEvents=true"));
        assert!(!seen[0].target.contains("pageToken"));
        assert!(seen[1].target.contains("pageToken=p2"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_failure_partway_through_paging_fails_the_whole_fetch() {
        // Returning the first page alone would make the sync delete everything else.
        let mock = mock::serve(vec![
            (200, json!({"items": [all_day("a")], "nextPageToken": "p2"}).to_string()),
            (500, String::new()),
        ])
        .await;
        assert!(client(&mock).events("c", 0, 1000).await.is_err());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn rate_limiting_is_retried_once() {
        let mock = mock::serve(vec![(429, String::new()), (200, json!({"items": [all_day("a")]}).to_string())]).await;
        assert_eq!(client(&mock).events("c", 0, 1000).await.unwrap().len(), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_rejected_token_means_reconnect() {
        let mock = mock::serve(vec![(401, String::new())]).await;
        assert!(matches!(client(&mock).calendars().await, Err(AppError::NeedsAuth(_))));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn calendar_list_reads_roles_names_and_paging() {
        let mock = mock::serve(vec![
            (200, json!({"items": [{"id": "me", "summary": "Me", "accessRole": "owner", "primary": true, "backgroundColor": "#123456"}], "nextPageToken": "n"}).to_string()),
            (200, json!({"items": [{"id": "h", "summary": "Holidays", "summaryOverride": "Days off", "accessRole": "reader", "selected": false}]}).to_string()),
        ])
        .await;
        let cals = client(&mock).calendars().await.unwrap();
        assert!(cals[0].is_default && !cals[0].read_only && cals[0].visible_by_default);
        assert_eq!(cals[0].color.as_deref(), Some("#123456"));
        assert_eq!(cals[1].name, "Days off");
        assert!(cals[1].read_only && !cals[1].visible_by_default);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn update_sends_only_the_change_guards_on_the_etag_and_notifies_guests() {
        let mock = mock::serve(vec![(200, "{}".into())]).await;
        let patch = EventPatch { title: Some("New".into()), ..Default::default() };
        client(&mock).update("c", &reference("ev1", true), &patch).await.unwrap();
        let seen = &mock.seen()[0];
        assert_eq!(seen.method, "PATCH");
        assert_eq!(seen.header("if-match"), ["\"e1\""]);
        assert!(seen.target.contains("sendUpdates=all"));
        assert_eq!(serde_json::from_str::<Value>(&seen.body).unwrap(), json!({"summary": "New"}));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_stale_etag_is_a_conflict_and_events_without_guests_stay_quiet() {
        let mock = mock::serve(vec![(412, String::new())]).await;
        let patch = EventPatch { title: Some("New".into()), ..Default::default() };
        let result = client(&mock).update("c", &reference("ev1", false), &patch).await;
        assert!(matches!(result, Err(AppError::Conflict)));
        assert!(mock.seen()[0].target.contains("sendUpdates=none"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn deleting_something_already_gone_is_success() {
        let mock = mock::serve(vec![(410, String::new()), (403, r#"{"error":{"message":"nope"}}"#.into())]).await;
        client(&mock).delete("c", &reference("ev1", false)).await.unwrap();
        assert!(client(&mock).delete("c", &reference("ev1", false)).await.is_err());
    }}
