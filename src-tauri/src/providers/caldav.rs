//! Generic CalDAV (RFC 4791), used for IONOS, iCloud, Nextcloud, Fastmail and the like.

use super::{EventRef, NewEvent};
use crate::error::{AppError, Result};
use crate::ical;
use crate::model::{EventPatch, RemoteCalendar, RemoteEvent};
use chrono::{DateTime, Utc};
use reqwest::header::{HeaderMap, CONTENT_TYPE, ETAG, IF_MATCH, IF_NONE_MATCH, LOCATION};
use reqwest::{Method, StatusCode};
use roxmltree::{Document, Node};
use url::Url;

const DAV: &str = "DAV:";
const CALDAV: &str = "urn:ietf:params:xml:ns:caldav";
const CS: &str = "http://calendarserver.org/ns/";
const APPLE: &str = "http://apple.com/ns/ical/";
const MAX_REDIRECTS: usize = 6;
const WRONG_PASSWORD: &str = "The server rejected this username or password.";

const PROP_DISCOVER: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<d:propfind xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav" xmlns:cs="http://calendarserver.org/ns/" xmlns:i="http://apple.com/ns/ical/">
  <d:prop>
    <d:resourcetype/><d:displayname/><d:current-user-principal/><d:current-user-privilege-set/>
    <c:calendar-home-set/><c:supported-calendar-component-set/><cs:getctag/><i:calendar-color/>
  </d:prop>
</d:propfind>"#;

/// Server URLs this app will send a password to. Anything else would put the
/// password on the wire in the clear.
pub fn validate_server_url(raw: &str) -> Result<Url> {
    let trimmed = raw.trim();
    let with_scheme = if trimmed.contains("://") { trimmed.to_string() } else { format!("https://{trimmed}") };
    let url = Url::parse(&with_scheme)?;
    if url.host_str().is_none() {
        return Err(AppError::msg("That doesn't look like a valid address."));
    }
    match url.scheme() {
        "https" => Ok(url),
        "http" if is_loopback(&url) => Ok(url),
        _ => Err(AppError::msg("Use an https:// address so your password isn't sent unencrypted.")),
    }
}

fn is_loopback(url: &Url) -> bool {
    matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"))
}

/// Redirects are followed by hand because credentials must not go wherever a
/// server points. iCloud moves between subdomains, so the same parent domain is
/// allowed, but only ever over https.
fn may_follow(from: &Url, to: &Url) -> bool {
    if to.scheme() != "https" && !(is_loopback(from) && is_loopback(to)) {
        return false;
    }
    match (from.host_str(), to.host_str()) {
        (Some(a), Some(b)) => a == b || parent_domain(a).is_some_and(|p| Some(p) == parent_domain(b)),
        _ => false,
    }
}

fn parent_domain(host: &str) -> Option<String> {
    let labels: Vec<&str> = host.rsplit('.').take(3).collect();
    if labels.len() < 2 || host.parse::<std::net::IpAddr>().is_ok() {
        return None;
    }
    // "co.uk"-style suffixes need the third label to mean anything.
    let short_suffix = labels[0].len() == 2 && labels[1].len() <= 3;
    let keep = if short_suffix { 3 } else { 2 };
    if labels.len() < keep {
        return None;
    }
    Some(labels[..keep].iter().rev().copied().collect::<Vec<_>>().join("."))
}

fn ok_props<'a, 'input>(response: Node<'a, 'input>) -> impl Iterator<Item = Node<'a, 'input>> {
    response
        .children()
        .filter(|n| n.has_tag_name((DAV, "propstat")))
        .filter(|ps| {
            // A missing status is treated as success; some servers omit it.
            ps.children()
                .find(|n| n.has_tag_name((DAV, "status")))
                .and_then(|n| n.text())
                .is_none_or(|t| t.contains(" 200"))
        })
        .filter_map(|ps| ps.children().find(|n| n.has_tag_name((DAV, "prop"))))
}

fn prop<'a, 'input>(response: Node<'a, 'input>, ns: &str, name: &str) -> Option<Node<'a, 'input>> {
    ok_props(response).find_map(|p| p.children().find(|n| n.has_tag_name((ns, name))))
}

fn prop_text(response: Node<'_, '_>, ns: &str, name: &str) -> Option<String> {
    prop(response, ns, name).and_then(|n| n.text()).map(|t| t.trim().to_string()).filter(|t| !t.is_empty())
}

fn prop_href(response: Node<'_, '_>, ns: &str, name: &str) -> Option<String> {
    prop(response, ns, name)?
        .children()
        .find(|n| n.has_tag_name((DAV, "href")))
        .and_then(|n| n.text())
        .map(|t| t.trim().to_string())
}

fn responses<'a, 'input>(doc: &'a Document<'input>) -> impl Iterator<Item = Node<'a, 'input>> {
    doc.descendants().filter(|n| n.has_tag_name((DAV, "response")))
}

fn response_href(response: Node<'_, '_>) -> Option<String> {
    response.children().find(|n| n.has_tag_name((DAV, "href"))).and_then(|n| n.text()).map(|t| t.trim().to_string())
}

fn is_calendar(response: Node<'_, '_>) -> bool {
    prop(response, DAV, "resourcetype").is_some_and(|rt| rt.children().any(|n| n.has_tag_name((CALDAV, "calendar"))))
}

fn holds_events(response: Node<'_, '_>) -> bool {
    match prop(response, CALDAV, "supported-calendar-component-set") {
        // Absent means the server doesn't restrict components.
        None => true,
        Some(set) => set
            .children()
            .filter(|n| n.has_tag_name((CALDAV, "comp")))
            .any(|n| n.attribute("name").is_some_and(|v| v.eq_ignore_ascii_case("VEVENT"))),
    }
}

fn is_writable(response: Node<'_, '_>) -> bool {
    match prop(response, DAV, "current-user-privilege-set") {
        // Not reported: assume writable and let a failed PUT say otherwise.
        None => true,
        Some(set) => set.descendants().any(|n| {
            n.tag_name().namespace() == Some(DAV)
                && matches!(n.tag_name().name(), "write" | "write-content" | "bind" | "all")
        }),
    }
}

fn normalize_color(raw: Option<String>) -> Option<String> {
    let value = raw?;
    let hex = value.trim().strip_prefix('#')?;
    if !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    match hex.len() {
        // Apple writes #RRGGBBAA.
        6 | 8 => Some(format!("#{}", &hex[..6])),
        _ => None,
    }
}

fn parse_calendar(response: Node<'_, '_>, href: String) -> RemoteCalendar {
    let fallback_name = href.trim_end_matches('/').rsplit('/').next().unwrap_or("Calendar").to_string();
    RemoteCalendar {
        name: prop_text(response, DAV, "displayname").unwrap_or(fallback_name),
        color: normalize_color(prop_text(response, APPLE, "calendar-color")),
        read_only: !is_writable(response),
        is_default: false,
        visible_by_default: true,
        change_tag: prop_text(response, CS, "getctag"),
        remote_id: href,
    }
}

/// Parses a calendar-home listing into the collections that can hold events.
pub fn parse_calendar_list(xml: &str) -> Result<Vec<RemoteCalendar>> {
    let doc = parse_xml(xml)?;
    let found = responses(&doc)
        .filter(|r| is_calendar(*r) && holds_events(*r))
        .filter_map(|r| response_href(r).map(|h| parse_calendar(r, h)))
        .collect();
    Ok(found)
}

fn parse_xml(xml: &str) -> Result<Document<'_>> {
    Document::parse(xml).map_err(|_| AppError::msg("The server sent a reply that couldn't be read."))
}

/// `remote_id` is the resource's href, plus `#<ms>` when it names one occurrence.
fn split_remote_id(remote_id: &str) -> (&str, Option<i64>) {
    match remote_id.rsplit_once('#') {
        Some((href, key)) => match key.parse() {
            Ok(k) => (href, Some(k)),
            Err(_) => (remote_id, None),
        },
        None => (remote_id, None),
    }
}

fn instance_to_remote(href: &str, etag: Option<&str>, i: ical::Instance) -> RemoteEvent {
    RemoteEvent {
        remote_id: match i.recurrence_key {
            Some(key) => format!("{href}#{key}"),
            None => href.to_string(),
        },
        etag: etag.map(str::to_string),
        title: i.title,
        all_day: i.all_day,
        start: i.start,
        end: i.end,
        location: i.location,
        notes: i.notes,
        meeting_url: i.meeting_url,
        web_url: i.web_url,
        recurring: i.recurring,
        attendees: i.attendees,
        organizer: i.organizer,
        tentative: i.tentative,
    }
}

/// Parses a calendar-query reply. An unreadable resource costs that event only.
pub fn parse_event_report(xml: &str, from: i64, to: i64, local: chrono_tz::Tz) -> Result<Vec<RemoteEvent>> {
    let doc = parse_xml(xml)?;
    let mut out = vec![];
    for response in responses(&doc) {
        let Some(href) = response_href(response) else { continue };
        let Some(data) = prop(response, CALDAV, "calendar-data").and_then(|n| n.text()) else { continue };
        let etag = prop_text(response, DAV, "getetag");
        match ical::parse(data) {
            Ok(cal) => out.extend(
                ical::expand(&cal, from, to, local)
                    .into_iter()
                    .map(|i| instance_to_remote(&href, etag.as_deref(), i)),
            ),
            Err(e) => log::warn!("skipping unreadable calendar object: {e}"),
        }
    }
    Ok(out)
}

fn time_range_query(from: i64, to: i64) -> String {
    let fmt = |ms: i64| {
        DateTime::<Utc>::from_timestamp_millis(ms).unwrap_or_default().format("%Y%m%dT%H%M%SZ").to_string()
    };
    format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<c:calendar-query xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
  <d:prop><d:getetag/><c:calendar-data/></d:prop>
  <c:filter><c:comp-filter name="VCALENDAR"><c:comp-filter name="VEVENT">
    <c:time-range start="{}" end="{}"/>
  </c:comp-filter></c:comp-filter></c:filter>
</c:calendar-query>"#,
        fmt(from),
        fmt(to)
    )
}

struct DavResponse {
    status: StatusCode,
    etag: Option<String>,
    final_url: Url,
    body: String,
}

pub struct CalDav {
    /// Must be built with redirects disabled; see [`may_follow`].
    pub http: reqwest::Client,
    pub base: Url,
    pub username: String,
    pub password: String,
}

impl CalDav {
    async fn request(&self, method: &str, url: &Url, depth: Option<&str>, body: Option<String>, headers: HeaderMap) -> Result<DavResponse> {
        let method = Method::from_bytes(method.as_bytes()).map_err(|e| AppError::msg(e.to_string()))?;
        let mut current = url.clone();
        for _ in 0..MAX_REDIRECTS {
            let mut req = self
                .http
                .request(method.clone(), current.clone())
                .basic_auth(&self.username, Some(&self.password))
                .headers(headers.clone());
            if let Some(d) = depth {
                req = req.header("Depth", d);
            }
            if let Some(b) = &body {
                req = req.body(b.clone());
            }
            let resp = req.send().await?;
            let status = resp.status();
            if status.is_redirection() && status != StatusCode::NOT_MODIFIED {
                let location = resp.headers().get(LOCATION).and_then(|v| v.to_str().ok()).map(str::to_string);
                let Some(location) = location else { break };
                let next = current.join(&location)?;
                if !may_follow(&current, &next) {
                    return Err(AppError::msg("The server tried to redirect to a different site, so your password was not sent."));
                }
                current = next;
                continue;
            }
            let etag = resp.headers().get(ETAG).and_then(|v| v.to_str().ok()).map(str::to_string);
            let body = resp.text().await?;
            return Ok(DavResponse { status, etag, final_url: current, body });
        }
        Err(AppError::msg("The server redirected too many times."))
    }

    fn xml_headers() -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(CONTENT_TYPE, "application/xml; charset=utf-8".parse().expect("static header"));
        h
    }

    async fn propfind(&self, url: &Url, depth: &str) -> Result<DavResponse> {
        self.request("PROPFIND", url, Some(depth), Some(PROP_DISCOVER.to_string()), Self::xml_headers()).await
    }

    fn origin(&self) -> Result<Url> {
        Ok(self.base.join("/")?)
    }

    fn starting_points(&self) -> Result<Vec<Url>> {
        let well_known = self.base.join("/.well-known/caldav")?;
        if matches!(self.base.path(), "" | "/") {
            Ok(vec![well_known, self.origin()?])
        } else {
            Ok(vec![self.base.clone(), well_known])
        }
    }

    pub async fn calendars(&self) -> Result<Vec<RemoteCalendar>> {
        for start in self.starting_points()? {
            let resp = self.propfind(&start, "0").await?;
            if resp.status == StatusCode::UNAUTHORIZED {
                return Err(AppError::NeedsAuth(WRONG_PASSWORD.into()));
            }
            if resp.status != StatusCode::MULTI_STATUS {
                continue;
            }
            let Ok(doc) = Document::parse(&resp.body) else { continue };
            let Some(me) = responses(&doc).next() else { continue };

            // Pasted the address of one calendar, as IONOS's own instructions suggest.
            if is_calendar(me) {
                let href = response_href(me).unwrap_or_else(|| resp.final_url.path().to_string());
                return Ok(vec![parse_calendar(me, href)]);
            }
            let home = match prop_href(me, CALDAV, "calendar-home-set") {
                Some(h) => Some(h),
                None => match prop_href(me, DAV, "current-user-principal") {
                    Some(principal) => {
                        let url = resp.final_url.join(&principal)?;
                        let reply = self.propfind(&url, "0").await?;
                        Document::parse(&reply.body)
                            .ok()
                            .and_then(|d| responses(&d).next().and_then(|r| prop_href(r, CALDAV, "calendar-home-set")))
                    }
                    None => None,
                },
            };
            let Some(home) = home else { continue };
            let url = resp.final_url.join(&home)?;
            let listing = self.propfind(&url, "1").await?;
            if listing.status != StatusCode::MULTI_STATUS {
                continue;
            }
            return parse_calendar_list(&listing.body);
        }
        Err(AppError::msg("No calendars were found at this address. Check the server address and try again."))
    }

    fn resolve(&self, href: &str) -> Result<Url> {
        Ok(self.base.join(href)?)
    }

    fn check_write(status: StatusCode) -> Result<()> {
        match status {
            s if s.is_success() => Ok(()),
            StatusCode::UNAUTHORIZED => Err(AppError::NeedsAuth(WRONG_PASSWORD.into())),
            StatusCode::PRECONDITION_FAILED | StatusCode::CONFLICT => Err(AppError::Conflict),
            StatusCode::NOT_FOUND | StatusCode::GONE => Err(AppError::NotFound),
            StatusCode::FORBIDDEN => Err(AppError::msg("The server doesn't allow changes to this calendar.")),
            s => Err(AppError::msg(format!("The server rejected the change ({s})."))),
        }
    }

    pub async fn events(&self, calendar: &str, from: i64, to: i64) -> Result<Vec<RemoteEvent>> {
        let url = self.resolve(calendar)?;
        let resp = self
            .request("REPORT", &url, Some("1"), Some(time_range_query(from, to)), Self::xml_headers())
            .await?;
        match resp.status {
            StatusCode::MULTI_STATUS => parse_event_report(&resp.body, from, to, ical::local_tz()),
            StatusCode::UNAUTHORIZED => Err(AppError::NeedsAuth(WRONG_PASSWORD.into())),
            StatusCode::NOT_FOUND | StatusCode::GONE => Err(AppError::NotFound),
            s => Err(AppError::msg(format!("The calendar server replied with an error ({s})."))),
        }
    }

    pub async fn create(&self, calendar: &str, event: &NewEvent) -> Result<()> {
        let uid = uuid::Uuid::new_v4().to_string();
        let cal = ical::new_event(&uid, &event.title, &event.location, &event.notes, event.when, Utc::now());
        let collection = if calendar.ends_with('/') { calendar.to_string() } else { format!("{calendar}/") };
        let url = self.resolve(&collection)?.join(&format!("{uid}.ics"))?;
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, "text/calendar; charset=utf-8".parse().expect("static header"));
        headers.insert(IF_NONE_MATCH, "*".parse().expect("static header"));
        let resp = self.request("PUT", &url, None, Some(ical::serialize(&cal)), headers).await?;
        Self::check_write(resp.status)
    }

    /// Fetches the object fresh, so the edit applies to what's on the server now
    /// and If-Match catches anyone who changes it in between.
    async fn fetch_object(&self, url: &Url) -> Result<(ical::Component, Option<String>)> {
        let resp = self.request("GET", url, None, None, HeaderMap::new()).await?;
        Self::check_write(resp.status)?;
        let cal = ical::parse(&resp.body).map_err(|_| AppError::msg("The server sent calendar data that couldn't be read."))?;
        Ok((cal, resp.etag))
    }

    async fn put_object(&self, url: &Url, cal: &ical::Component, etag: Option<&str>) -> Result<()> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, "text/calendar; charset=utf-8".parse().expect("static header"));
        if let Some(value) = etag.and_then(|e| e.parse().ok()) {
            headers.insert(IF_MATCH, value);
        }
        let resp = self.request("PUT", url, None, Some(ical::serialize(cal)), headers).await?;
        Self::check_write(resp.status)
    }

    pub async fn update(&self, event: &EventRef<'_>, patch: &EventPatch) -> Result<()> {
        let (href, key) = split_remote_id(event.remote_id);
        let url = self.resolve(href)?;
        let (mut cal, etag) = self.fetch_object(&url).await?;
        ical::apply_patch(&mut cal, key, patch, Utc::now(), ical::local_tz()).map_err(AppError::Message)?;
        self.put_object(&url, &cal, etag.as_deref()).await
    }

    pub async fn delete(&self, event: &EventRef<'_>) -> Result<()> {
        let (href, key) = split_remote_id(event.remote_id);
        let url = self.resolve(href)?;
        let Some(key) = key else {
            return self.delete_object(&url, event.etag).await;
        };
        let (mut cal, etag) = match self.fetch_object(&url).await {
            Ok(found) => found,
            Err(AppError::NotFound) => return Ok(()),
            Err(e) => return Err(e),
        };
        ical::exclude_occurrence(&mut cal, key, Utc::now(), ical::local_tz()).map_err(AppError::Message)?;
        if ical::has_events(&cal) {
            self.put_object(&url, &cal, etag.as_deref()).await
        } else {
            self.delete_object(&url, etag.as_deref()).await
        }
    }

    async fn delete_object(&self, url: &Url, etag: Option<&str>) -> Result<()> {
        let mut headers = HeaderMap::new();
        if let Some(value) = etag.and_then(|e| e.parse().ok()) {
            headers.insert(IF_MATCH, value);
        }
        let resp = self.request("DELETE", url, None, None, headers).await?;
        match Self::check_write(resp.status) {
            Ok(()) | Err(AppError::NotFound) => Ok(()),
            Err(e) => Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOME_LISTING: &str = r##"<?xml version="1.0"?>
<D:multistatus xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav" xmlns:CS="http://calendarserver.org/ns/" xmlns:IC="http://apple.com/ns/ical/">
  <D:response><D:href>/caldav/</D:href>
    <D:propstat><D:prop><D:resourcetype><D:collection/></D:resourcetype></D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat>
  </D:response>
  <D:response><D:href>/caldav/work/</D:href>
    <D:propstat><D:prop>
      <D:resourcetype><D:collection/><C:calendar/></D:resourcetype>
      <D:displayname>Work &amp; Life</D:displayname>
      <IC:calendar-color>#FF2968FF</IC:calendar-color>
      <CS:getctag>ctag-1</CS:getctag>
      <D:current-user-privilege-set><D:privilege><D:read/></D:privilege><D:privilege><D:write/></D:privilege></D:current-user-privilege-set>
      <C:supported-calendar-component-set><C:comp name="VEVENT"/><C:comp name="VTODO"/></C:supported-calendar-component-set>
    </D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat>
    <D:propstat><D:prop><D:sync-token/></D:prop><D:status>HTTP/1.1 404 Not Found</D:status></D:propstat>
  </D:response>
  <D:response><D:href>/caldav/tasks/</D:href>
    <D:propstat><D:prop>
      <D:resourcetype><D:collection/><C:calendar/></D:resourcetype>
      <C:supported-calendar-component-set><C:comp name="VTODO"/></C:supported-calendar-component-set>
    </D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat>
  </D:response>
  <D:response><D:href>/caldav/shared/</D:href>
    <D:propstat><D:prop>
      <D:resourcetype><D:collection/><C:calendar/></D:resourcetype>
      <D:current-user-privilege-set><D:privilege><D:read/></D:privilege></D:current-user-privilege-set>
    </D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat>
  </D:response>
  <D:response><D:href>/caldav/inbox/</D:href>
    <D:propstat><D:prop>
      <D:resourcetype><D:collection/><C:schedule-inbox/></D:resourcetype>
    </D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat>
  </D:response>
</D:multistatus>"##;

    #[test]
    fn listing_keeps_event_calendars_only_and_reads_their_properties() {
        let cals = parse_calendar_list(HOME_LISTING).unwrap();
        assert_eq!(cals.iter().map(|c| c.remote_id.as_str()).collect::<Vec<_>>(), ["/caldav/work/", "/caldav/shared/"]);
        let work = &cals[0];
        assert_eq!(work.name, "Work & Life");
        assert_eq!(work.color.as_deref(), Some("#FF2968"));
        assert_eq!(work.change_tag.as_deref(), Some("ctag-1"));
        assert!(!work.read_only);
        assert!(cals[1].read_only);
        assert_eq!(cals[1].name, "shared");
    }

    #[test]
    fn any_namespace_prefix_is_understood() {
        let xml = r#"<multistatus xmlns="DAV:"><response><href>/c/</href><propstat><prop>
            <resourcetype><collection/><cal:calendar xmlns:cal="urn:ietf:params:xml:ns:caldav"/></resourcetype>
            </prop><status>HTTP/1.1 200 OK</status></propstat></response></multistatus>"#;
        assert_eq!(parse_calendar_list(xml).unwrap().len(), 1);
    }

    #[test]
    fn report_expands_series_and_decodes_every_escaping_style() {
        let xml = r#"<?xml version="1.0"?>
<d:multistatus xmlns:d="DAV:" xmlns:cal="urn:ietf:params:xml:ns:caldav">
  <d:response><d:href>/c/series.ics</d:href><d:propstat><d:prop>
    <d:getetag>"e1"</d:getetag>
    <cal:calendar-data><![CDATA[BEGIN:VCALENDAR
BEGIN:VEVENT
UID:s
DTSTART:20260105T100000Z
DURATION:PT1H
RRULE:FREQ=DAILY;COUNT=2
SUMMARY:Daily
END:VEVENT
END:VCALENDAR
]]></cal:calendar-data>
  </d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>
  <d:response><d:href>/c/one.ics</d:href><d:propstat><d:prop>
    <d:getetag>"e2"</d:getetag>
    <cal:calendar-data>BEGIN:VCALENDAR&#13;
BEGIN:VEVENT&#13;
UID:o&#13;
DTSTART:20260106T100000Z&#13;
SUMMARY:Q&amp;A&#13;
END:VEVENT&#13;
END:VCALENDAR&#13;
</cal:calendar-data>
  </d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>
  <d:response><d:href>/c/broken.ics</d:href><d:propstat><d:prop>
    <cal:calendar-data>garbage</cal:calendar-data>
  </d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>
  <d:response><d:href>/c/missing.ics</d:href><d:status>HTTP/1.1 404 Not Found</d:status></d:response>
</d:multistatus>"#;
        let from = 1_767_225_600_000; // 2026-01-01
        let to = 1_798_761_600_000; // 2027-01-01
        let mut events = parse_event_report(xml, from, to, chrono_tz::UTC).unwrap();
        events.sort_by_key(|e| e.start);
        assert_eq!(events.len(), 3);
        assert_eq!(events[0].remote_id, format!("/c/series.ics#{}", events[0].start));
        assert_eq!(events[0].etag.as_deref(), Some("\"e1\""));
        assert!(events[0].recurring);
        let single = events.iter().find(|e| e.remote_id == "/c/one.ics").unwrap();
        assert_eq!(single.title, "Q&A");
        assert!(!single.recurring);
    }

    #[test]
    fn remote_ids_split_into_resource_and_occurrence() {
        assert_eq!(split_remote_id("/c/a.ics"), ("/c/a.ics", None));
        assert_eq!(split_remote_id("/c/a.ics#1767607200000"), ("/c/a.ics", Some(1767607200000)));
        assert_eq!(split_remote_id("/c/a#b.ics"), ("/c/a#b.ics", None));
    }

    #[test]
    fn passwords_are_only_sent_over_https_except_to_this_machine() {
        assert!(validate_server_url("https://dav.mailbusiness.ionos.de").is_ok());
        assert_eq!(validate_server_url("caldav.icloud.com").unwrap().scheme(), "https");
        assert!(validate_server_url("http://calendar.example.com").is_err());
        assert!(validate_server_url("http://127.0.0.1:5232/").is_ok());
        assert!(validate_server_url("http://localhost:5232/").is_ok());
        assert!(validate_server_url("ftp://x.com").is_err());
    }

    fn u(s: &str) -> Url {
        Url::parse(s).unwrap()
    }

    #[test]
    fn redirects_stay_within_the_same_site_and_on_https() {
        assert!(may_follow(&u("https://caldav.icloud.com/"), &u("https://p12-caldav.icloud.com/1/")));
        assert!(may_follow(&u("https://dav.mailbusiness.ionos.co.uk/.well-known/caldav"), &u("https://dav.mailbusiness.ionos.co.uk/caldav/")));
        assert!(!may_follow(&u("https://caldav.icloud.com/"), &u("https://evil.example/")));
        assert!(!may_follow(&u("https://caldav.icloud.com/"), &u("http://p12-caldav.icloud.com/")));
    }

    #[test]
    fn shared_public_suffixes_are_not_treated_as_the_same_site() {
        assert!(!may_follow(&u("https://a.example.co.uk/"), &u("https://b.other.co.uk/")));
        assert!(may_follow(&u("https://a.example.co.uk/"), &u("https://b.example.co.uk/")));
    }

    #[test]
    fn ip_addresses_have_no_parent_domain() {
        assert!(!may_follow(&u("https://10.0.0.1/"), &u("https://20.0.0.1/")));
    }

    #[test]
    fn colors_are_normalized_and_junk_is_rejected() {
        assert_eq!(normalize_color(Some("#FF2968FF".into())).as_deref(), Some("#FF2968"));
        assert_eq!(normalize_color(Some("#ff2968".into())).as_deref(), Some("#ff2968"));
        assert_eq!(normalize_color(Some("red".into())), None);
        assert_eq!(normalize_color(Some("#12".into())), None);
        assert_eq!(normalize_color(Some("#zzzzzz".into())), None);
    }

    #[test]
    fn hostile_xml_is_rejected_without_expansion() {
        let bomb = r#"<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]><d:multistatus xmlns:d="DAV:">&b;</d:multistatus>"#;
        assert!(parse_calendar_list(bomb).is_err());
    }
}
