//! Exercises the CalDAV client against a real server. Ignored by default because
//! it needs one running; the README explains how to start Radicale for it.
//!
//!   KALA_TEST_CALDAV_URL=http://127.0.0.1:5232/ KALA_TEST_CALDAV_USER=tester \
//!   KALA_TEST_CALDAV_PASS=secret cargo test --test caldav_live -- --ignored
//!
//! The account's calendar is modified, so point it at a throwaway server only.

use chrono::{Duration, TimeZone, Utc};
use kala_lib::error::AppError;
use kala_lib::model::{EventPatch, RemoteEvent, When};
use kala_lib::providers::caldav::{validate_server_url, CalDav};
use kala_lib::providers::{EventRef, NewEvent};

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} must be set"))
}

fn client(password: &str) -> CalDav {
    CalDav {
        http: reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()).build().unwrap(),
        base: validate_server_url(&env("KALA_TEST_CALDAV_URL")).unwrap(),
        username: env("KALA_TEST_CALDAV_USER"),
        password: password.to_string(),
    }
}

fn ms(y: i32, mo: u32, d: u32, h: u32) -> i64 {
    Utc.with_ymd_and_hms(y, mo, d, h, 0, 0).unwrap().timestamp_millis()
}

fn window() -> (i64, i64) {
    (ms(2031, 1, 1, 0), ms(2031, 12, 31, 0))
}

fn target(ev: &RemoteEvent) -> EventRef<'_> {
    EventRef { remote_id: &ev.remote_id, etag: ev.etag.as_deref(), has_attendees: false }
}

async fn fetch(c: &CalDav, cal: &str) -> Vec<RemoteEvent> {
    let (from, to) = window();
    let mut events = c.events(cal, from, to).await.unwrap();
    events.sort_by_key(|e| e.start);
    events
}

/// One test, because they all share the server's single calendar.
#[tokio::test(flavor = "current_thread")]
#[ignore]
async fn full_round_trip_against_a_real_server() {
    let c = client(&env("KALA_TEST_CALDAV_PASS"));

    // A wrong password is reported as such, not as "no calendars".
    let err = client("definitely-wrong").calendars().await.unwrap_err();
    assert!(matches!(err, AppError::NeedsAuth(_)), "got {err:?}");

    // Discovery walks from the server root down to the calendar collections.
    let calendars = c.calendars().await.unwrap();
    assert!(!calendars.is_empty(), "create a calendar on the server first");
    let cal = calendars[0].remote_id.clone();
    assert!(!calendars[0].read_only);

    for ev in fetch(&c, &cal).await {
        c.delete(&target(&ev)).await.unwrap();
    }

    // Create.
    let when = When { all_day: false, start: ms(2031, 3, 10, 9), end: ms(2031, 3, 10, 10) };
    let new_event = NewEvent {
        title: "Review, part 1; draft".into(),
        location: "Room 3".into(),
        notes: "Line one\nLine two\nhttps://acme.zoom.us/j/1".into(),
        when,
    };
    c.create(&cal, &new_event).await.unwrap();
    let events = fetch(&c, &cal).await;
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].title, "Review, part 1; draft");
    assert_eq!(events[0].notes, new_event.notes);
    assert_eq!(events[0].start, when.start);
    assert_eq!(events[0].meeting_url.as_deref(), Some("https://acme.zoom.us/j/1"));
    assert!(events[0].etag.is_some());

    // Update only the title: the rest must survive.
    let patch = EventPatch { title: Some("Renamed".into()), ..Default::default() };
    c.update(&target(&events[0]), &patch).await.unwrap();
    let updated = fetch(&c, &cal).await;
    assert_eq!(updated[0].title, "Renamed");
    assert_eq!(updated[0].location, "Room 3");
    assert_eq!(updated[0].notes, new_event.notes);

    // The old etag is now stale, so a delayed edit is refused rather than
    // silently overwriting. The client re-reads before writing, so forge the race
    // at the delete, which trusts the etag it was given.
    let stale = c.delete(&target(&events[0])).await;
    assert!(matches!(stale, Err(AppError::Conflict)), "got {stale:?}");

    // All-day.
    let day = When { all_day: true, start: ms(2031, 4, 1, 0), end: ms(2031, 4, 2, 0) };
    c.create(&cal, &NewEvent { title: "Holiday".into(), location: String::new(), notes: String::new(), when: day })
        .await
        .unwrap();
    let events = fetch(&c, &cal).await;
    let holiday = events.iter().find(|e| e.title == "Holiday").unwrap();
    assert!(holiday.all_day);
    assert_eq!((holiday.start, holiday.end), (day.start, day.end));
    c.delete(&target(holiday)).await.unwrap();

    // Delete.
    let current = fetch(&c, &cal).await;
    c.delete(&target(&current[0])).await.unwrap();
    assert!(fetch(&c, &cal).await.is_empty());

    // Deleting something already gone is fine.
    c.delete(&target(&current[0])).await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
#[ignore]
async fn recurring_series_edits_touch_one_occurrence_only() {
    let c = client(&env("KALA_TEST_CALDAV_PASS"));
    let calendars = c.calendars().await.unwrap();
    let cal = calendars[0].remote_id.trim_end_matches('/').to_string() + "/";
    for ev in fetch(&c, &cal).await {
        let _ = c.delete(&target(&ev)).await;
    }

    // Put a three-day daily series directly on the server, since the app only
    // creates single events.
    let href = format!("{cal}series-test.ics");
    let url = c.base.join(&href).unwrap();
    let body = "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//Test//EN\r\nBEGIN:VEVENT\r\nUID:series-test\r\n\
DTSTAMP:20310101T000000Z\r\nDTSTART;TZID=Europe/Berlin:20310505T090000\r\nDURATION:PT1H\r\n\
RRULE:FREQ=DAILY;COUNT=3\r\nSUMMARY:Daily\r\nX-KEEP:yes\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n";
    let put = c
        .http
        .put(url)
        .basic_auth(&c.username, Some(&c.password))
        .header("Content-Type", "text/calendar")
        .body(body)
        .send()
        .await
        .unwrap();
    assert!(put.status().is_success(), "seed failed: {}", put.status());

    let events = fetch(&c, &cal).await;
    assert_eq!(events.len(), 3);
    assert!(events.iter().all(|e| e.recurring));
    // 09:00 in Berlin in May is 07:00 UTC.
    assert_eq!(events[0].start, ms(2031, 5, 5, 7));
    assert_eq!(events[1].start - events[0].start, Duration::days(1).num_milliseconds());

    // Rename the middle one.
    let patch = EventPatch { title: Some("Special".into()), ..Default::default() };
    c.update(&target(&events[1]), &patch).await.unwrap();
    let edited = fetch(&c, &cal).await;
    assert_eq!(edited.iter().map(|e| e.title.as_str()).collect::<Vec<_>>(), ["Daily", "Special", "Daily"]);

    // Rename it again: it must update the override, not stack a second one.
    let again = EventPatch { title: Some("Very special".into()), ..Default::default() };
    c.update(&target(&edited[1]), &again).await.unwrap();
    let edited = fetch(&c, &cal).await;
    assert_eq!(edited.len(), 3);
    assert_eq!(edited[1].title, "Very special");

    // Move the last one to the afternoon.
    let moved = When { all_day: false, start: ms(2031, 5, 7, 13), end: ms(2031, 5, 7, 14) };
    let patch = EventPatch { when: Some(moved), ..Default::default() };
    c.update(&target(&edited[2]), &patch).await.unwrap();
    let edited = fetch(&c, &cal).await;
    assert_eq!(edited[2].start, moved.start);

    // Delete the first occurrence: the others stay.
    c.delete(&target(&edited[0])).await.unwrap();
    let left = fetch(&c, &cal).await;
    assert_eq!(left.iter().map(|e| e.title.as_str()).collect::<Vec<_>>(), ["Very special", "Daily"]);

    // Delete the moved one by its original slot, which removes its override too.
    c.delete(&target(&left[1])).await.unwrap();
    let left = fetch(&c, &cal).await;
    assert_eq!(left.len(), 1);

    // The last occurrence leaves an empty-looking series on the server. Clean up.
    let cleanup = c.http.delete(c.base.join(&href).unwrap()).basic_auth(&c.username, Some(&c.password)).send().await.unwrap();
    assert!(cleanup.status().is_success());
    assert!(fetch(&c, &cal).await.is_empty());
}
