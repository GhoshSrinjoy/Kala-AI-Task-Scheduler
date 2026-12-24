use super::{check_api, date_to_ms, sane_end, send, tolerant_items, EventRef, NewEvent};
use crate::error::{AppError, Result};
use crate::model::{Attendee, EventPatch, RemoteCalendar, RemoteEvent, When};
use crate::text::find_meeting_url;
use chrono::{DateTime, NaiveDateTime, SecondsFormat, Utc};
use serde::Deserialize;
use serde_json::{json, Map, Value};

pub const BASE: &str = "https://graph.microsoft.com/v1.0";
const SERVICE: &str = "Microsoft";
const EVENT_SELECT: &str = "id,subject,body,start,end,isAllDay,location,onlineMeeting,webLink,isCancelled,\
attendees,organizer,type,showAs";
// Asking for UTC and plain text up front avoids handling Windows zone names and
// Outlook's HTML on our side.
const PREFER_TIME_ZONE: &str = "outlook.timezone=\"UTC\"";
const PREFER_TEXT_BODY: &str = "outlook.body-content-type=\"text\"";

pub struct Microsoft {
    pub http: reqwest::Client,
    pub token: String,
    pub base: String,
}

#[derive(Deserialize)]
struct Page {
    #[serde(default)]
    value: Vec<Value>,
    #[serde(rename = "@odata.nextLink")]
    next: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CalendarItem {
    id: String,
    name: Option<String>,
    hex_color: Option<String>,
    #[serde(default)]
    can_edit: bool,
    #[serde(default)]
    is_default_calendar: bool,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct Time {
    date_time: Option<String>,
}

#[derive(Deserialize, Default)]
struct Body {
    content: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct Location {
    display_name: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct OnlineMeeting {
    join_url: Option<String>,
}

#[derive(Deserialize, Default)]
struct EmailAddress {
    name: Option<String>,
    address: Option<String>,
}

#[derive(Deserialize, Default)]
struct ResponseStatus {
    response: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct Person {
    email_address: Option<EmailAddress>,
    status: Option<ResponseStatus>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct EventItem {
    id: String,
    #[serde(rename = "@odata.etag")]
    etag: Option<String>,
    subject: Option<String>,
    body: Option<Body>,
    start: Option<Time>,
    end: Option<Time>,
    #[serde(default)]
    is_all_day: bool,
    location: Option<Location>,
    online_meeting: Option<OnlineMeeting>,
    web_link: Option<String>,
    #[serde(default)]
    is_cancelled: bool,
    #[serde(default)]
    attendees: Vec<Person>,
    organizer: Option<Person>,
    #[serde(rename = "type")]
    kind: Option<String>,
    show_as: Option<String>,
}

fn parse_utc(value: &str) -> Option<i64> {
    let n = NaiveDateTime::parse_from_str(value, "%Y-%m-%dT%H:%M:%S%.f").ok()?;
    Some(n.and_utc().timestamp_millis())
}

/// All-day events are midnight-to-midnight; only the date part is meaningful.
fn parse_date_part(value: &str) -> Option<i64> {
    date_to_ms(value.get(0..10)?)
}

fn map_event(item: EventItem) -> Option<RemoteEvent> {
    if item.is_cancelled {
        return None;
    }
    let raw_start = item.start.as_ref()?.date_time.as_deref()?;
    let raw_end = item.end.as_ref()?.date_time.as_deref()?;
    let (start, end) = if item.is_all_day {
        (parse_date_part(raw_start)?, parse_date_part(raw_end)?)
    } else {
        (parse_utc(raw_start)?, parse_utc(raw_end)?)
    };
    let notes = item.body.and_then(|b| b.content).unwrap_or_default().trim().to_string();
    let location = item.location.and_then(|l| l.display_name).unwrap_or_default();
    let meeting_url = item
        .online_meeting
        .and_then(|m| m.join_url)
        .filter(|u| u.starts_with("https://"))
        .or_else(|| find_meeting_url(&[&location, &notes]));
    let organizer = item.organizer.and_then(|o| o.email_address).and_then(|e| e.name.or(e.address));
    Some(RemoteEvent {
        remote_id: item.id,
        etag: item.etag,
        title: item.subject.filter(|s| !s.is_empty()).unwrap_or_else(|| "Busy".into()),
        all_day: item.is_all_day,
        start,
        end: sane_end(start, end),
        location,
        notes,
        meeting_url,
        web_url: item.web_link,
        recurring: matches!(item.kind.as_deref(), Some("occurrence" | "exception")),
        attendees: item
            .attendees
            .into_iter()
            .map(|p| {
                let email = p.email_address.unwrap_or_default();
                Attendee { name: email.name, email: email.address, status: p.status.and_then(|s| s.response) }
            })
            .collect(),
        organizer,
        tentative: item.show_as.as_deref() == Some("tentative"),
    })
}

fn time_json(ms: i64) -> Value {
    let t = DateTime::<Utc>::from_timestamp_millis(ms).unwrap_or_default();
    json!({ "dateTime": t.to_rfc3339_opts(SecondsFormat::Secs, true).trim_end_matches('Z'), "timeZone": "UTC" })
}

fn apply_when(body: &mut Map<String, Value>, when: When) {
    body.insert("isAllDay".into(), json!(when.all_day));
    body.insert("start".into(), time_json(when.start));
    body.insert("end".into(), time_json(when.end));
}

fn patch_body(patch: &EventPatch) -> Value {
    let mut body = Map::new();
    if let Some(v) = &patch.title {
        body.insert("subject".into(), json!(v));
    }
    if let Some(v) = &patch.location {
        body.insert("location".into(), json!({ "displayName": v }));
    }
    if let Some(v) = &patch.notes {
        body.insert("body".into(), json!({ "contentType": "text", "content": v }));
    }
    if let Some(when) = patch.when {
        apply_when(&mut body, when);
    }
    Value::Object(body)
}

fn create_body(event: &NewEvent) -> Value {
    let mut body = Map::new();
    body.insert("subject".into(), json!(event.title));
    body.insert("location".into(), json!({ "displayName": event.location }));
    body.insert("body".into(), json!({ "contentType": "text", "content": event.notes }));
    apply_when(&mut body, event.when);
    Value::Object(body)
}

impl Microsoft {
    fn url(&self, segments: &[&str]) -> Result<url::Url> {
        let mut url = url::Url::parse(&self.base)?;
        url.path_segments_mut()
            .map_err(|_| AppError::msg("Invalid Microsoft API address."))?
            .extend(segments);
        Ok(url)
    }

    pub async fn calendars(&self) -> Result<Vec<RemoteCalendar>> {
        let mut next = Some(format!(
            "{}?$select=id,name,hexColor,canEdit,isDefaultCalendar&$top=100",
            self.url(&["me", "calendars"])?
        ));
        let mut out = vec![];
        while let Some(url) = next.take() {
            let resp = send(|| self.http.get(&url).bearer_auth(&self.token)).await?;
            let page: Page = check_api(resp, SERVICE).await?.json().await?;
            for item in tolerant_items::<CalendarItem>(page.value) {
                out.push(RemoteCalendar {
                    name: item.name.unwrap_or_else(|| "Calendar".into()),
                    // Graph reports "auto" calendars with an empty color.
                    color: item.hex_color.filter(|c| c.starts_with('#')),
                    read_only: !item.can_edit,
                    is_default: item.is_default_calendar,
                    visible_by_default: true,
                    change_tag: None,
                    remote_id: item.id,
                });
            }
            next = page.next;
        }
        Ok(out)
    }

    pub async fn events(&self, calendar: &str, from: i64, to: i64) -> Result<Vec<RemoteEvent>> {
        let format = |ms: i64| {
            DateTime::<Utc>::from_timestamp_millis(ms).unwrap_or_default().to_rfc3339_opts(SecondsFormat::Secs, true)
        };
        let mut first = self.url(&["me", "calendars", calendar, "calendarView"])?;
        first
            .query_pairs_mut()
            .append_pair("startDateTime", &format(from))
            .append_pair("endDateTime", &format(to))
            .append_pair("$top", "200")
            .append_pair("$select", EVENT_SELECT);
        let mut next = Some(first.to_string());
        let mut out = vec![];
        while let Some(url) = next.take() {
            let resp = send(|| {
                self.http
                    .get(&url)
                    .bearer_auth(&self.token)
                    .header("Prefer", PREFER_TIME_ZONE)
                    .header("Prefer", PREFER_TEXT_BODY)
            })
            .await?;
            let page: Page = check_api(resp, SERVICE).await?.json().await?;
            out.extend(tolerant_items::<EventItem>(page.value).into_iter().filter_map(map_event));
            next = page.next;
        }
        Ok(out)
    }

    pub async fn create(&self, calendar: &str, event: &NewEvent) -> Result<()> {
        let url = self.url(&["me", "calendars", calendar, "events"])?;
        let resp = self.http.post(url).bearer_auth(&self.token).json(&create_body(event)).send().await?;
        check_api(resp, SERVICE).await?;
        Ok(())
    }

    pub async fn update(&self, event: &EventRef<'_>, patch: &EventPatch) -> Result<()> {
        let url = self.url(&["me", "events", event.remote_id])?;
        let mut req = self.http.patch(url).bearer_auth(&self.token).json(&patch_body(patch));
        if let Some(etag) = event.etag {
            req = req.header(reqwest::header::IF_MATCH, etag);
        }
        check_api(req.send().await?, SERVICE).await?;
        Ok(())
    }

    pub async fn delete(&self, event: &EventRef<'_>) -> Result<()> {
        let url = self.url(&["me", "events", event.remote_id])?;
        let resp = self.http.delete(url).bearer_auth(&self.token).send().await?;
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
    fn maps_a_teams_meeting() {
        let ev = map(json!({
            "id": "AAMk", "@odata.etag": "W/\"abc\"",
            "subject": "Review",
            "body": {"contentType": "text", "content": "  Notes here  "},
            "start": {"dateTime": "2026-11-02T09:00:00.0000000", "timeZone": "UTC"},
            "end": {"dateTime": "2026-11-02T09:30:00.0000000", "timeZone": "UTC"},
            "isAllDay": false,
            "location": {"displayName": "Room 2"},
            "onlineMeeting": {"joinUrl": "https://teams.microsoft.com/l/meetup-join/1"},
            "webLink": "https://outlook.office365.com/owa/?itemid=1",
            "type": "occurrence",
            "showAs": "tentative",
            "attendees": [{"emailAddress": {"name":"Ann","address":"a@x.com"}, "status": {"response":"accepted"}}],
            "organizer": {"emailAddress": {"name":"Org","address":"o@x.com"}}
        }))
        .unwrap();
        assert_eq!(ev.start, 1_793_610_000_000); // 2026-11-02T09:00:00Z
        assert_eq!(ev.notes, "Notes here");
        assert_eq!(ev.etag.as_deref(), Some("W/\"abc\""));
        assert_eq!(ev.meeting_url.as_deref(), Some("https://teams.microsoft.com/l/meetup-join/1"));
        assert!(ev.recurring);
        assert!(ev.tentative);
        assert_eq!(ev.attendees[0].status.as_deref(), Some("accepted"));
        assert_eq!(ev.organizer.as_deref(), Some("Org"));
    }

    #[test]
    fn all_day_uses_only_the_date_part() {
        let ev = map(json!({
            "id":"a","subject":"Off","isAllDay":true,
            "start":{"dateTime":"2026-11-02T00:00:00.0000000","timeZone":"UTC"},
            "end":{"dateTime":"2026-11-03T00:00:00.0000000","timeZone":"UTC"}
        }))
        .unwrap();
        assert!(ev.all_day);
        assert_eq!(ev.end - ev.start, 86_400_000);
    }

    #[test]
    fn cancelled_events_are_skipped() {
        assert!(map(json!({"id":"a","isCancelled":true})).is_none());
    }

    #[test]
    fn writes_use_utc_without_an_offset_suffix() {
        let body = patch_body(&EventPatch {
            when: Some(When { all_day: false, start: 1_793_610_000_000, end: 1_793_611_800_000 }),
            ..Default::default()
        });
        assert_eq!(body["start"], json!({"dateTime":"2026-11-02T09:00:00","timeZone":"UTC"}));
        assert_eq!(body["isAllDay"], json!(false));
    }

    #[test]
    fn untouched_notes_stay_out_of_the_patch_so_teams_details_survive() {
        let body = patch_body(&EventPatch { title: Some("New".into()), ..Default::default() });
        assert!(body.get("body").is_none());
        assert_eq!(body["subject"], "New");
    }

    fn timed(id: &str) -> Value {
        json!({
            "id": id, "subject": id,
            "start": {"dateTime": "2026-11-02T09:00:00.0000000", "timeZone": "UTC"},
            "end": {"dateTime": "2026-11-02T10:00:00.0000000", "timeZone": "UTC"}
        })
    }

    fn client(mock: &mock::Mock) -> Microsoft {
        Microsoft { http: reqwest::Client::new(), token: "tok".into(), base: mock.base.clone() }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn events_follow_next_links_and_ask_for_utc_plain_text() {
        let mock = mock::serve(vec![
            (200, json!({"value": [timed("a")], "@odata.nextLink": "{base}/next?page=2"}).to_string()),
            (200, json!({"value": [timed("b")]}).to_string()),
        ])
        .await;
        let events = client(&mock).events("cal/1", 0, 1000).await.unwrap();
        assert_eq!(events.iter().map(|e| e.remote_id.as_str()).collect::<Vec<_>>(), ["a", "b"]);

        let seen = mock.seen();
        assert!(seen[0].target.contains("/me/calendars/cal%2F1/calendarView?"), "{}", seen[0].target);
        assert!(seen[0].target.contains("startDateTime=1970-01-01T00%3A00%3A00Z"), "{}", seen[0].target);
        assert_eq!(seen[1].target, "/next?page=2");
        for request in &seen {
            assert_eq!(request.header("authorization"), ["Bearer tok"]);
            let prefer = request.header("prefer").join(",");
            assert!(prefer.contains(r#"outlook.timezone="UTC""#), "{prefer}");
            assert!(prefer.contains(r#"outlook.body-content-type="text""#), "{prefer}");
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_failure_partway_through_paging_fails_the_whole_fetch() {
        let mock = mock::serve(vec![
            (200, json!({"value": [timed("a")], "@odata.nextLink": "{base}/next"}).to_string()),
            (500, String::new()),
        ])
        .await;
        assert!(client(&mock).events("c", 0, 1000).await.is_err());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn calendars_report_edit_rights_and_auto_color_becomes_a_fallback() {
        let mock = mock::serve(vec![(
            200,
            json!({"value": [
                {"id": "a", "name": "Work", "canEdit": true, "isDefaultCalendar": true, "hexColor": "#ff0000"},
                {"id": "b", "name": "Shared", "canEdit": false, "hexColor": ""}
            ]})
            .to_string(),
        )])
        .await;
        let cals = client(&mock).calendars().await.unwrap();
        assert!(cals[0].is_default && !cals[0].read_only);
        assert_eq!(cals[0].color.as_deref(), Some("#ff0000"));
        assert!(cals[1].read_only);
        assert_eq!(cals[1].color, None);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn update_targets_the_occurrence_and_deleting_a_missing_event_succeeds() {
        let mock = mock::serve(vec![(200, "{}".into()), (404, String::new())]).await;
        let target = EventRef { remote_id: "occ/1", etag: Some("W/\"x\""), has_attendees: false };
        let patch = EventPatch { title: Some("New".into()), ..Default::default() };
        client(&mock).update(&target, &patch).await.unwrap();
        client(&mock).delete(&target).await.unwrap();
        let seen = mock.seen();
        assert_eq!(seen[0].method, "PATCH");
        assert_eq!(seen[0].target, "/me/events/occ%2F1");
        assert_eq!(seen[0].header("if-match"), ["W/\"x\""]);
        assert_eq!(serde_json::from_str::<Value>(&seen[0].body).unwrap(), json!({"subject": "New"}));
        assert_eq!(seen[1].method, "DELETE");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn missing_permission_means_reconnect() {
        let mock = mock::serve(vec![(403, r#"{"error":{"code":"ErrorAccessDenied"}}"#.into())]).await;
        assert!(matches!(client(&mock).calendars().await, Err(AppError::NeedsAuth(_))));
    }}
