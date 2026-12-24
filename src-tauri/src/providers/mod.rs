pub mod caldav;
pub mod google;
pub mod microsoft;

use crate::error::{AppError, Result};
use crate::model::{EventPatch, RemoteCalendar, RemoteEvent, When};
use reqwest::{RequestBuilder, Response, StatusCode};
use std::time::Duration;

/// What the app needs from any account, whichever service is behind it.
pub enum Connection {
    Google(google::Google),
    Microsoft(microsoft::Microsoft),
    CalDav(caldav::CalDav),
}

/// Fields for a brand-new event.
#[derive(Debug, Clone)]
pub struct NewEvent {
    pub title: String,
    pub location: String,
    pub notes: String,
    pub when: When,
}

/// What a write needs to know about the event it's changing.
#[derive(Debug, Clone)]
pub struct EventRef<'a> {
    pub remote_id: &'a str,
    pub etag: Option<&'a str>,
    pub has_attendees: bool,
}

impl Connection {
    pub async fn calendars(&self) -> Result<Vec<RemoteCalendar>> {
        match self {
            Connection::Google(c) => c.calendars().await,
            Connection::Microsoft(c) => c.calendars().await,
            Connection::CalDav(c) => c.calendars().await,
        }
    }

    pub async fn events(&self, calendar: &str, from: i64, to: i64) -> Result<Vec<RemoteEvent>> {
        match self {
            Connection::Google(c) => c.events(calendar, from, to).await,
            Connection::Microsoft(c) => c.events(calendar, from, to).await,
            Connection::CalDav(c) => c.events(calendar, from, to).await,
        }
    }

    pub async fn create(&self, calendar: &str, event: &NewEvent) -> Result<()> {
        match self {
            Connection::Google(c) => c.create(calendar, event).await,
            Connection::Microsoft(c) => c.create(calendar, event).await,
            Connection::CalDav(c) => c.create(calendar, event).await,
        }
    }

    pub async fn update(&self, calendar: &str, event: &EventRef<'_>, patch: &EventPatch) -> Result<()> {
        match self {
            Connection::Google(c) => c.update(calendar, event, patch).await,
            Connection::Microsoft(c) => c.update(event, patch).await,
            Connection::CalDav(c) => c.update(event, patch).await,
        }
    }

    pub async fn delete(&self, calendar: &str, event: &EventRef<'_>) -> Result<()> {
        match self {
            Connection::Google(c) => c.delete(calendar, event).await,
            Connection::Microsoft(c) => c.delete(event).await,
            Connection::CalDav(c) => c.delete(event).await,
        }
    }
}

/// Sends a request, retrying once when the server is rate-limiting or briefly
/// unwell. Anything still failing is left for the next sync cycle.
pub(crate) async fn send(build: impl Fn() -> RequestBuilder) -> Result<Response> {
    let first = build().send().await?;
    let status = first.status();
    if status != StatusCode::TOO_MANY_REQUESTS && status != StatusCode::SERVICE_UNAVAILABLE {
        return Ok(first);
    }
    let wait = first
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(2)
        .min(10);
    tokio::time::sleep(Duration::from_secs(wait)).await;
    Ok(build().send().await?)
}

/// Turns a bearer-token API's status into the app's error vocabulary, so the
/// sync engine can tell "reconnect" from "try later".
pub(crate) async fn check_api(resp: Response, service: &str) -> Result<Response> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    let body = resp.text().await.unwrap_or_default();
    Err(match status {
        StatusCode::UNAUTHORIZED => AppError::NeedsAuth(format!("{service} sign-in expired. Reconnect this account.")),
        StatusCode::FORBIDDEN if is_permission_problem(&body) => {
            AppError::NeedsAuth(format!("{service} didn't grant calendar access. Reconnect and allow it."))
        }
        StatusCode::NOT_FOUND | StatusCode::GONE => AppError::NotFound,
        StatusCode::PRECONDITION_FAILED | StatusCode::CONFLICT => AppError::Conflict,
        StatusCode::TOO_MANY_REQUESTS => AppError::msg(format!("{service} is rate-limiting requests. Will retry shortly.")),
        s if s.is_server_error() => AppError::msg(format!("{service} is having trouble. Will retry shortly.")),
        s => AppError::msg(format!("{service} rejected the request ({s}): {}", brief_error(&body))),
    })
}

fn is_permission_problem(body: &str) -> bool {
    let b = body.to_ascii_lowercase();
    b.contains("insufficient") || b.contains("accessdenied") || b.contains("erroraccessdenied")
}

fn brief_error(body: &str) -> String {
    let parsed: Option<serde_json::Value> = serde_json::from_str(body).ok();
    let message = parsed
        .as_ref()
        .and_then(|v| v.pointer("/error/message"))
        .and_then(|v| v.as_str())
        .unwrap_or("no details");
    message.chars().take(200).collect()
}

/// Parses each array item on its own: one event in a shape we don't expect
/// costs that event, not the whole calendar.
pub(crate) fn tolerant_items<T: serde::de::DeserializeOwned>(items: Vec<serde_json::Value>) -> Vec<T> {
    let total = items.len();
    let parsed: Vec<T> = items.into_iter().filter_map(|v| serde_json::from_value(v).ok()).collect();
    if parsed.len() != total {
        log::warn!("skipped {} unreadable items of {total}", total - parsed.len());
    }
    parsed
}

pub(crate) fn utc_midnight_date(ms: i64) -> String {
    chrono::DateTime::<chrono::Utc>::from_timestamp_millis(ms)
        .unwrap_or_default()
        .format("%Y-%m-%d")
        .to_string()
}

pub(crate) fn date_to_ms(date: &str) -> Option<i64> {
    let d = chrono::NaiveDate::parse_from_str(date, "%Y-%m-%d").ok()?;
    Some(d.and_hms_opt(0, 0, 0)?.and_utc().timestamp_millis())
}

/// Google and Graph reject an event whose end isn't after its start. Calendars
/// do contain zero-length events, so they're given a sliver of duration to draw.
pub(crate) fn sane_end(start: i64, end: i64) -> i64 {
    if end > start {
        end
    } else {
        start + 30 * 60 * 1000
    }
}

/// A real socket speaking just enough HTTP to test the clients' behaviour on the
/// wire: paging, headers, retries and how each status is treated.
#[cfg(test)]
pub(crate) mod mock {
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[derive(Debug, Clone)]
    pub struct Seen {
        pub method: String,
        pub target: String,
        pub headers: Vec<(String, String)>,
        pub body: String,
    }

    impl Seen {
        pub fn header(&self, name: &str) -> Vec<&str> {
            self.headers.iter().filter(|(k, _)| k == name).map(|(_, v)| v.as_str()).collect()
        }
    }

    pub struct Mock {
        pub base: String,
        seen: Arc<Mutex<Vec<Seen>>>,
    }

    impl Mock {
        pub fn seen(&self) -> Vec<Seen> {
            self.seen.lock().unwrap().clone()
        }
    }

    /// Serves these replies in order, one per request. `{base}` in a body becomes
    /// the server's own address, for APIs that return absolute next-page links.
    pub async fn serve(replies: Vec<(u16, String)>) -> Mock {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(vec![]));
        let (record, own_base) = (seen.clone(), base.clone());
        tokio::spawn(async move {
            for (status, body) in replies {
                let (mut socket, _) = listener.accept().await.unwrap();
                let request = read_request(&mut socket).await;
                record.lock().unwrap().push(request);
                let body = body.replace("{base}", &own_base);
                let reply = format!(
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nRetry-After: 0\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(reply.as_bytes()).await.unwrap();
                socket.shutdown().await.ok();
            }
        });
        Mock { base, seen }
    }

    async fn read_request(socket: &mut tokio::net::TcpStream) -> Seen {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            let n = socket.read(&mut chunk).await.unwrap();
            buf.extend_from_slice(&chunk[..n]);
            let text = String::from_utf8_lossy(&buf).to_string();
            let Some(split) = text.find("\r\n\r\n") else {
                if n == 0 {
                    panic!("connection closed before the request finished");
                }
                continue;
            };
            let mut lines = text[..split].lines();
            let mut first = lines.next().unwrap().split_whitespace();
            let (method, target) = (first.next().unwrap().to_string(), first.next().unwrap().to_string());
            let headers: Vec<(String, String)> = lines
                .filter_map(|l| l.split_once(':'))
                .map(|(k, v)| (k.to_ascii_lowercase(), v.trim().to_string()))
                .collect();
            let declared: usize = headers
                .iter()
                .find(|(k, _)| k == "content-length")
                .and_then(|(_, v)| v.parse().ok())
                .unwrap_or(0);
            let body = &text[split + 4..];
            if body.len() >= declared {
                return Seen { method, target, headers, body: body.to_string() };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn date_helpers_round_trip() {
        let ms = date_to_ms("2026-11-02").unwrap();
        assert_eq!(utc_midnight_date(ms), "2026-11-02");
        assert_eq!(date_to_ms("nope"), None);
    }

    #[test]
    fn permission_problems_are_told_apart_from_other_403s() {
        assert!(is_permission_problem(r#"{"error":{"errors":[{"reason":"insufficientPermissions"}]}}"#));
        assert!(is_permission_problem(r#"{"error":{"code":"ErrorAccessDenied"}}"#));
        assert!(!is_permission_problem(r#"{"error":{"message":"calendar is read-only"}}"#));
    }

    #[test]
    fn one_bad_item_does_not_sink_the_rest() {
        #[derive(serde::Deserialize)]
        struct T {
            #[allow(dead_code)]
            id: String,
        }
        let items = vec![serde_json::json!({"id":"a"}), serde_json::json!({"id":5}), serde_json::json!({"id":"b"})];
        assert_eq!(tolerant_items::<T>(items).len(), 2);
    }
}
