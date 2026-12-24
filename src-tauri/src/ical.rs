//! Just enough iCalendar (RFC 5545) for CalDAV. Edits work on the parsed tree and
//! touch only the properties that changed, so alarms, attendees and vendor
//! extensions we don't understand survive the round trip.

use crate::model::{Attendee, EventPatch, When};
use crate::text::find_meeting_url;
use chrono::{DateTime, Duration, NaiveDate, NaiveDateTime, TimeZone, Utc};
use chrono_tz::Tz;
use std::collections::{HashMap, HashSet};

const MAX_OCCURRENCES: u16 = 4000;
const DATE_FMT: &str = "%Y%m%d";
const LOCAL_FMT: &str = "%Y%m%dT%H%M%S";
const UTC_FMT: &str = "%Y%m%dT%H%M%SZ";

#[derive(Debug, Clone, PartialEq)]
pub struct Prop {
    pub name: String,
    pub params: Vec<(String, String)>,
    pub value: String,
}

impl Prop {
    fn new(name: &str, value: impl Into<String>) -> Self {
        Prop { name: name.into(), params: vec![], value: value.into() }
    }

    fn param(&self, name: &str) -> Option<&str> {
        self.params.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Component {
    pub name: String,
    pub props: Vec<Prop>,
    pub children: Vec<Component>,
}

impl Component {
    fn new(name: &str) -> Self {
        Component { name: name.into(), ..Default::default() }
    }

    fn prop(&self, name: &str) -> Option<&Prop> {
        self.props.iter().find(|p| p.name == name)
    }

    fn props_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Prop> + 'a {
        self.props.iter().filter(move |p| p.name == name)
    }

    fn text(&self, name: &str) -> String {
        self.prop(name).map(|p| unescape_text(&p.value)).unwrap_or_default()
    }

    fn set(&mut self, prop: Prop) {
        self.remove(&prop.name.clone());
        self.props.push(prop);
    }

    fn remove(&mut self, name: &str) {
        self.props.retain(|p| p.name != name);
    }

    fn set_text(&mut self, name: &str, value: &str) {
        if value.is_empty() {
            self.remove(name);
        } else {
            self.set(Prop::new(name, escape_text(value)));
        }
    }
}

// ---- parsing and serializing ----

pub fn parse(input: &str) -> Result<Component, String> {
    let mut stack: Vec<Component> = vec![];
    let mut root: Option<Component> = None;
    for line in unfold(input) {
        let Some(prop) = parse_line(&line) else { continue };
        match prop.name.as_str() {
            "BEGIN" => stack.push(Component::new(&prop.value.to_ascii_uppercase())),
            "END" => {
                let done = stack.pop().ok_or("END without BEGIN")?;
                match stack.last_mut() {
                    Some(parent) => parent.children.push(done),
                    None => {
                        root = Some(done);
                        break;
                    }
                }
            }
            _ => {
                if let Some(current) = stack.last_mut() {
                    current.props.push(prop);
                }
            }
        }
    }
    root.ok_or_else(|| "no complete calendar found".to_string())
}

fn unfold(input: &str) -> Vec<String> {
    let mut lines: Vec<String> = vec![];
    for raw in input.split('\n') {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if line.is_empty() {
            continue;
        }
        if line.starts_with(' ') || line.starts_with('\t') {
            if let Some(last) = lines.last_mut() {
                last.push_str(&line[1..]);
            }
        } else {
            lines.push(line.to_string());
        }
    }
    lines
}

fn parse_line(line: &str) -> Option<Prop> {
    let b = line.as_bytes();
    let mut i = line.find([';', ':'])?;
    let name = line[..i].to_ascii_uppercase();
    let mut params = vec![];
    while b[i] == b';' {
        let key_start = i + 1;
        let eq = key_start + line[key_start..].find('=')?;
        let key = line[key_start..eq].to_ascii_uppercase();
        let (value, next) = if b.get(eq + 1) == Some(&b'"') {
            let close = eq + 2 + line[eq + 2..].find('"')?;
            (line[eq + 2..close].to_string(), close + 1)
        } else {
            let end = eq + 1 + line[eq + 1..].find([';', ':'])?;
            (line[eq + 1..end].to_string(), end)
        };
        params.push((key, value));
        i = next;
        if i >= b.len() {
            return None;
        }
    }
    if b[i] != b':' {
        return None;
    }
    Some(Prop { name, params, value: line[i + 1..].to_string() })
}

pub fn serialize(c: &Component) -> String {
    let mut out = String::new();
    write_component(c, &mut out);
    out
}

fn write_component(c: &Component, out: &mut String) {
    write_folded(&format!("BEGIN:{}", c.name), out);
    for p in &c.props {
        let mut line = p.name.clone();
        for (k, v) in &p.params {
            line.push(';');
            line.push_str(k);
            line.push('=');
            if v.contains([':', ';', ',']) {
                line.push('"');
                line.push_str(v);
                line.push('"');
            } else {
                line.push_str(v);
            }
        }
        line.push(':');
        line.push_str(&p.value);
        write_folded(&line, out);
    }
    for child in &c.children {
        write_component(child, out);
    }
    write_folded(&format!("END:{}", c.name), out);
}

/// Folds at 75 octets as RFC 5545 requires, never inside a UTF-8 sequence.
fn write_folded(line: &str, out: &mut String) {
    let mut used = 0;
    for ch in line.chars() {
        let len = ch.len_utf8();
        if used + len > 75 {
            out.push_str("\r\n ");
            used = 1;
        }
        out.push(ch);
        used += len;
    }
    out.push_str("\r\n");
}

fn unescape_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') | Some('N') => out.push('\n'),
            Some(other) => out.push(other),
            None => {}
        }
    }
    out
}

fn escape_text(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace(';', "\\;")
        .replace(',', "\\,")
        .replace("\r\n", "\\n")
        .replace('\n', "\\n")
}

// ---- time ----

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Moment {
    Date(NaiveDate),
    Utc(DateTime<Utc>),
    Zoned(NaiveDateTime, Tz),
    Floating(NaiveDateTime),
}

impl Moment {
    pub fn to_ms(self, local: Tz) -> i64 {
        match self {
            Moment::Date(d) => date_ms(d),
            Moment::Utc(t) => t.timestamp_millis(),
            Moment::Zoned(n, tz) => wall_clock_ms(n, tz),
            Moment::Floating(n) => wall_clock_ms(n, local),
        }
    }

    fn is_date(self) -> bool {
        matches!(self, Moment::Date(_))
    }

    /// Writes `ms` in this moment's own form, which is how RECURRENCE-ID and
    /// EXDATE must match the series they refer to.
    fn write_like(self, ms: i64, local: Tz, name: &str) -> Prop {
        let Some(utc) = DateTime::<Utc>::from_timestamp_millis(ms) else {
            return Prop::new(name, "");
        };
        match self {
            Moment::Date(_) => Prop {
                name: name.into(),
                params: vec![("VALUE".into(), "DATE".into())],
                value: utc.format(DATE_FMT).to_string(),
            },
            Moment::Utc(_) => Prop::new(name, utc.format(UTC_FMT).to_string()),
            Moment::Zoned(_, tz) => Prop {
                name: name.into(),
                params: vec![("TZID".into(), tz.name().into())],
                value: utc.with_timezone(&tz).format(LOCAL_FMT).to_string(),
            },
            Moment::Floating(_) => Prop::new(name, utc.with_timezone(&local).format(LOCAL_FMT).to_string()),
        }
    }
}

fn date_ms(d: NaiveDate) -> i64 {
    d.and_hms_opt(0, 0, 0).map_or(0, |n| n.and_utc().timestamp_millis())
}

fn wall_clock_ms(n: NaiveDateTime, tz: Tz) -> i64 {
    match tz.from_local_datetime(&n) {
        chrono::LocalResult::Single(t) => t.timestamp_millis(),
        chrono::LocalResult::Ambiguous(first, _) => first.timestamp_millis(),
        // Inside a DST gap: that wall-clock time doesn't exist, so move past it.
        chrono::LocalResult::None => tz
            .from_local_datetime(&(n + Duration::hours(1)))
            .earliest()
            .map_or_else(|| n.and_utc().timestamp_millis(), |t| t.timestamp_millis()),
    }
}

fn parse_moment_value(value: &str, is_date: bool, tz: Option<Tz>, tzid_given: bool, local: Tz) -> Option<Moment> {
    let value = value.trim();
    if is_date || !value.contains('T') {
        return NaiveDate::parse_from_str(value, DATE_FMT).ok().map(Moment::Date);
    }
    if let Some(stripped) = value.strip_suffix(['Z', 'z']) {
        let n = NaiveDateTime::parse_from_str(stripped, LOCAL_FMT).ok()?;
        return Some(Moment::Utc(n.and_utc()));
    }
    let n = NaiveDateTime::parse_from_str(value, LOCAL_FMT).ok()?;
    Some(match (tz, tzid_given) {
        (Some(tz), _) => Moment::Zoned(n, tz),
        // A TZID we can't resolve: the local zone is the least surprising guess.
        (None, true) => Moment::Zoned(n, local),
        (None, false) => Moment::Floating(n),
    })
}

fn parse_moments(prop: &Prop, cal: &Component, local: Tz) -> Vec<Moment> {
    let is_date = prop.param("VALUE").is_some_and(|v| v.eq_ignore_ascii_case("DATE"));
    let tzid = prop.param("TZID");
    let tz = tzid.and_then(|id| resolve_tz(id, cal));
    prop.value
        .split(',')
        .filter_map(|v| parse_moment_value(v, is_date, tz, tzid.is_some(), local))
        .collect()
}

fn parse_moment(prop: &Prop, cal: &Component, local: Tz) -> Option<Moment> {
    parse_moments(prop, cal, local).into_iter().next()
}

fn resolve_tz(tzid: &str, cal: &Component) -> Option<Tz> {
    let id = tzid.trim();
    if let Ok(tz) = id.parse::<Tz>() {
        return Some(tz);
    }
    // Vendor-prefixed ids like /mozilla.org/20070129_1/Europe/Paris.
    let segments: Vec<&str> = id.split('/').collect();
    for take in [3usize, 2] {
        if segments.len() >= take {
            if let Ok(tz) = segments[segments.len() - take..].join("/").parse::<Tz>() {
                return Some(tz);
            }
        }
    }
    let named_in_vtimezone = cal
        .children
        .iter()
        .find(|c| c.name == "VTIMEZONE" && c.prop("TZID").is_some_and(|p| p.value.trim() == id))
        .and_then(|c| c.prop("X-LIC-LOCATION"))
        .and_then(|p| p.value.trim().parse::<Tz>().ok());
    named_in_vtimezone.or_else(|| windows_zone(id))
}

/// Exchange-backed servers write Windows zone names instead of IANA ones.
fn windows_zone(id: &str) -> Option<Tz> {
    let iana = match id {
        "UTC" | "Coordinated Universal Time" => "UTC",
        "GMT Standard Time" | "Greenwich Standard Time" => "Europe/London",
        "W. Europe Standard Time" => "Europe/Berlin",
        "Central Europe Standard Time" => "Europe/Budapest",
        "Central European Standard Time" => "Europe/Warsaw",
        "Romance Standard Time" => "Europe/Paris",
        "E. Europe Standard Time" | "GTB Standard Time" => "Europe/Athens",
        "FLE Standard Time" => "Europe/Kyiv",
        "Russian Standard Time" => "Europe/Moscow",
        "Turkey Standard Time" => "Europe/Istanbul",
        "Israel Standard Time" => "Asia/Jerusalem",
        "Arabian Standard Time" => "Asia/Dubai",
        "India Standard Time" => "Asia/Kolkata",
        "China Standard Time" => "Asia/Shanghai",
        "Singapore Standard Time" => "Asia/Singapore",
        "Tokyo Standard Time" => "Asia/Tokyo",
        "Korea Standard Time" => "Asia/Seoul",
        "AUS Eastern Standard Time" => "Australia/Sydney",
        "New Zealand Standard Time" => "Pacific/Auckland",
        "Eastern Standard Time" => "America/New_York",
        "Central Standard Time" => "America/Chicago",
        "Mountain Standard Time" => "America/Denver",
        "Pacific Standard Time" => "America/Los_Angeles",
        "Atlantic Standard Time" => "America/Halifax",
        "E. South America Standard Time" => "America/Sao_Paulo",
        _ => return None,
    };
    iana.parse().ok()
}

pub fn local_tz() -> Tz {
    iana_time_zone::get_timezone().ok().and_then(|n| n.parse().ok()).unwrap_or(Tz::UTC)
}

fn parse_duration(value: &str) -> Option<Duration> {
    let value = value.trim();
    let (negative, rest) = match value.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, value.strip_prefix('+').unwrap_or(value)),
    };
    let rest = rest.strip_prefix('P')?;
    let mut total = Duration::zero();
    let mut number = String::new();
    for c in rest.chars() {
        match c {
            'T' => {}
            '0'..='9' => number.push(c),
            unit => {
                let n: i64 = number.parse().ok()?;
                number.clear();
                total += match unit {
                    'W' => Duration::weeks(n),
                    'D' => Duration::days(n),
                    'H' => Duration::hours(n),
                    'M' => Duration::minutes(n),
                    'S' => Duration::seconds(n),
                    _ => return None,
                };
            }
        }
    }
    Some(if negative { -total } else { total })
}

// ---- recurrence ----

/// The `rrule` crate rejects the inconsistent UNTIL forms real servers emit, so
/// every UNTIL is rewritten to the UTC form it accepts.
fn normalize_rule(rule: &str, start: Moment, local: Tz) -> String {
    rule.trim()
        .split(';')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let Some(until) = part.strip_prefix("UNTIL=").or_else(|| part.strip_prefix("until=")) else {
                return part.to_string();
            };
            let zone = match start {
                Moment::Zoned(_, tz) => tz,
                Moment::Floating(_) => local,
                _ => Tz::UTC,
            };
            let ms = match parse_moment_value(until, false, Some(zone), true, local) {
                Some(Moment::Date(d)) => d
                    .and_hms_opt(23, 59, 59)
                    .map(|n| wall_clock_ms(n, zone))
                    .unwrap_or_default(),
                Some(m) => m.to_ms(local),
                None => return part.to_string(),
            };
            match DateTime::<Utc>::from_timestamp_millis(ms) {
                Some(t) => format!("UNTIL={}", t.format(UTC_FMT)),
                None => part.to_string(),
            }
        })
        .collect::<Vec<_>>()
        .join(";")
}

fn occurrences(start: Moment, rule: &str, from_ms: i64, to_ms: i64, local: Tz) -> Result<Vec<i64>, String> {
    let (dtstart, tz) = match start {
        Moment::Date(d) => (format!("DTSTART:{}T000000Z", d.format(DATE_FMT)), rrule::Tz::UTC),
        Moment::Utc(t) => (format!("DTSTART:{}", t.format(UTC_FMT)), rrule::Tz::UTC),
        Moment::Zoned(n, z) => (format!("DTSTART;TZID={}:{}", z.name(), n.format(LOCAL_FMT)), rrule::Tz::Tz(z)),
        Moment::Floating(n) => (format!("DTSTART;TZID={}:{}", local.name(), n.format(LOCAL_FMT)), rrule::Tz::Tz(local)),
    };
    let text = format!("{dtstart}\nRRULE:{}", normalize_rule(rule, start, local));
    let set: rrule::RRuleSet = text.parse().map_err(|e: rrule::RRuleError| e.to_string())?;
    let bound = |ms: i64| {
        tz.timestamp_millis_opt(ms).single().ok_or_else(|| "date out of range".to_string())
    };
    let result = set.after(bound(from_ms)?).before(bound(to_ms)?).all(MAX_OCCURRENCES);
    Ok(result.dates.iter().map(|d| d.timestamp_millis()).collect())
}

/// One concrete occurrence, ready to show.
#[derive(Debug, Clone, PartialEq)]
pub struct Instance {
    /// Identifies this occurrence within its series. None for one-off events.
    pub recurrence_key: Option<i64>,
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

fn event_span(ev: &Component, start: Moment, cal: &Component, local: Tz) -> i64 {
    let start_ms = start.to_ms(local);
    if let Some(end) = ev.prop("DTEND").and_then(|p| parse_moment(p, cal, local)) {
        return (end.to_ms(local) - start_ms).max(0);
    }
    if let Some(d) = ev.prop("DURATION").and_then(|p| parse_duration(&p.value)) {
        return d.num_milliseconds().max(0);
    }
    if start.is_date() {
        Duration::days(1).num_milliseconds()
    } else {
        0
    }
}

fn is_cancelled(ev: &Component) -> bool {
    ev.prop("STATUS").is_some_and(|p| p.value.eq_ignore_ascii_case("CANCELLED"))
}

fn person(prop: &Prop) -> (Option<String>, Option<String>) {
    let name = prop.param("CN").map(str::to_string).filter(|s| !s.is_empty());
    let email = prop
        .value
        .strip_prefix("mailto:")
        .or_else(|| prop.value.strip_prefix("MAILTO:"))
        .map(str::to_string);
    (name, email)
}

fn instance(ev: &Component, key: Option<i64>, start: i64, end: i64, all_day: bool, recurring: bool) -> Instance {
    let location = ev.text("LOCATION");
    let notes = ev.text("DESCRIPTION");
    let url = ev.text("URL");
    let conference = ev.text("X-GOOGLE-CONFERENCE");
    let attendees = ev
        .props_named("ATTENDEE")
        .map(|p| {
            let (name, email) = person(p);
            Attendee { name, email, status: p.param("PARTSTAT").map(|s| s.to_ascii_lowercase()) }
        })
        .collect();
    let organizer = ev.prop("ORGANIZER").and_then(|p| {
        let (name, email) = person(p);
        name.or(email)
    });
    let title = ev.text("SUMMARY");
    Instance {
        recurrence_key: key,
        title: if title.is_empty() { "Busy".into() } else { title },
        all_day,
        start,
        end,
        meeting_url: find_meeting_url(&[&conference, &url, &location, &notes]),
        web_url: Some(url).filter(|u| u.starts_with("https://") || u.starts_with("http://")),
        location,
        notes,
        recurring,
        attendees,
        organizer,
        tentative: ev.prop("STATUS").is_some_and(|p| p.value.eq_ignore_ascii_case("TENTATIVE")),
    }
}

/// Expands every event in a calendar object into its occurrences in the window.
pub fn expand(cal: &Component, from_ms: i64, to_ms: i64, local: Tz) -> Vec<Instance> {
    let events: Vec<&Component> = cal.children.iter().filter(|c| c.name == "VEVENT").collect();
    let mut overrides: HashMap<i64, &Component> = HashMap::new();
    for ev in &events {
        if let Some(key) = recurrence_key(ev, cal, local) {
            overrides.insert(key, ev);
        }
    }
    let overlaps = |start: i64, end: i64| start < to_ms && end.max(start + 1) > from_ms;

    let mut out = vec![];
    let mut handled: HashSet<i64> = HashSet::new();
    for ev in events.iter().filter(|e| e.prop("RECURRENCE-ID").is_none()) {
        let Some(start) = ev.prop("DTSTART").and_then(|p| parse_moment(p, cal, local)) else { continue };
        let start_ms = start.to_ms(local);
        let span = event_span(ev, start, cal, local);
        let all_day = start.is_date();
        let rules: Vec<&Prop> = ev.props_named("RRULE").collect();
        let rdates: Vec<i64> = ev
            .props_named("RDATE")
            .flat_map(|p| parse_moments(p, cal, local))
            .map(|m| m.to_ms(local))
            .collect();

        if rules.is_empty() && rdates.is_empty() {
            if !is_cancelled(ev) && overlaps(start_ms, start_ms + span) {
                out.push(instance(ev, None, start_ms, start_ms + span, all_day, false));
            }
            continue;
        }

        let mut starts: Vec<i64> = vec![];
        let earliest = from_ms - span - Duration::days(1).num_milliseconds();
        for rule in &rules {
            match occurrences(start, &rule.value, earliest, to_ms, local) {
                Ok(list) => starts.extend(list),
                Err(e) => {
                    // Better to show the first occurrence than lose the event.
                    log::warn!("skipping unparsable recurrence rule: {e}");
                    starts.push(start_ms);
                }
            }
        }
        starts.extend(rdates.iter().copied());
        starts.sort_unstable();
        starts.dedup();

        let excluded: HashSet<i64> = ev
            .props_named("EXDATE")
            .flat_map(|p| parse_moments(p, cal, local))
            .map(|m| m.to_ms(local))
            .collect();

        for occurrence in starts {
            if excluded.contains(&occurrence) {
                continue;
            }
            if let Some(over) = overrides.get(&occurrence) {
                handled.insert(occurrence);
                if let Some(i) = override_instance(over, occurrence, cal, local) {
                    if overlaps(i.start, i.end) {
                        out.push(i);
                    }
                }
                continue;
            }
            if overlaps(occurrence, occurrence + span) && !is_cancelled(ev) {
                out.push(instance(ev, Some(occurrence), occurrence, occurrence + span, all_day, true));
            }
        }
    }

    // Overrides not reached above: moved in from outside the window, or an
    // invitation to a single occurrence whose series we never received.
    for (key, over) in overrides {
        if handled.contains(&key) {
            continue;
        }
        let excluded_by_master = events.iter().filter(|e| e.prop("RECURRENCE-ID").is_none()).any(|m| {
            m.props_named("EXDATE").flat_map(|p| parse_moments(p, cal, local)).any(|d| d.to_ms(local) == key)
        });
        if excluded_by_master {
            continue;
        }
        if let Some(i) = override_instance(over, key, cal, local) {
            if overlaps(i.start, i.end) {
                out.push(i);
            }
        }
    }
    out.sort_by_key(|i| i.start);
    out
}

fn recurrence_key(ev: &Component, cal: &Component, local: Tz) -> Option<i64> {
    let prop = ev.prop("RECURRENCE-ID")?;
    parse_moment(prop, cal, local).map(|m| m.to_ms(local))
}

fn override_instance(ev: &Component, key: i64, cal: &Component, local: Tz) -> Option<Instance> {
    if is_cancelled(ev) {
        return None;
    }
    let start = ev.prop("DTSTART").and_then(|p| parse_moment(p, cal, local))?;
    let start_ms = start.to_ms(local);
    let end_ms = start_ms + event_span(ev, start, cal, local);
    Some(instance(ev, Some(key), start_ms, end_ms, start.is_date(), true))
}

// ---- writing ----

fn write_when(ev: &mut Component, when: When) {
    ev.remove("DURATION");
    let (start, end) = (ms_to_utc(when.start), ms_to_utc(when.end));
    if when.all_day {
        let date = |t: DateTime<Utc>, name: &str| Prop {
            name: name.into(),
            params: vec![("VALUE".into(), "DATE".into())],
            value: t.format(DATE_FMT).to_string(),
        };
        ev.set(date(start, "DTSTART"));
        ev.set(date(end, "DTEND"));
    } else {
        ev.set(Prop::new("DTSTART", start.format(UTC_FMT).to_string()));
        ev.set(Prop::new("DTEND", end.format(UTC_FMT).to_string()));
    }
}

fn ms_to_utc(ms: i64) -> DateTime<Utc> {
    DateTime::<Utc>::from_timestamp_millis(ms).unwrap_or_default()
}

fn stamp(ev: &mut Component, now: DateTime<Utc>) {
    let formatted = now.format(UTC_FMT).to_string();
    ev.set(Prop::new("DTSTAMP", formatted.clone()));
    ev.set(Prop::new("LAST-MODIFIED", formatted));
}

fn bump_sequence(ev: &mut Component) {
    let next = ev.prop("SEQUENCE").and_then(|p| p.value.trim().parse::<i64>().ok()).unwrap_or(0) + 1;
    ev.set(Prop::new("SEQUENCE", next.to_string()));
}

pub fn new_event(uid: &str, title: &str, location: &str, notes: &str, when: When, now: DateTime<Utc>) -> Component {
    let mut ev = Component::new("VEVENT");
    ev.set(Prop::new("UID", uid));
    stamp(&mut ev, now);
    write_when(&mut ev, when);
    ev.set_text("SUMMARY", title);
    ev.set_text("LOCATION", location);
    ev.set_text("DESCRIPTION", notes);
    let mut cal = Component::new("VCALENDAR");
    cal.props.push(Prop::new("VERSION", "2.0"));
    cal.props.push(Prop::new("PRODID", "-//Kala//Calendar//EN"));
    cal.children.push(ev);
    cal
}

fn apply_fields(ev: &mut Component, patch: &EventPatch) {
    if let Some(v) = &patch.title {
        ev.set_text("SUMMARY", v);
    }
    if let Some(v) = &patch.location {
        ev.set_text("LOCATION", v);
    }
    if let Some(v) = &patch.notes {
        ev.set_text("DESCRIPTION", v);
    }
    if let Some(when) = patch.when {
        write_when(ev, when);
    }
}

fn find_override(cal: &Component, key: i64, local: Tz) -> Option<usize> {
    cal.children.iter().position(|c| c.name == "VEVENT" && recurrence_key(c, cal, local) == Some(key))
}

fn find_master(cal: &Component) -> Option<usize> {
    cal.children.iter().position(|c| c.name == "VEVENT" && c.prop("RECURRENCE-ID").is_none())
}

/// Changes one event, or one occurrence of a series. An occurrence with no
/// override yet gets one cloned from the series, as RFC 5545 prescribes.
pub fn apply_patch(cal: &mut Component, key: Option<i64>, patch: &EventPatch, now: DateTime<Utc>, local: Tz) -> Result<(), String> {
    let index = match key {
        None => find_master(cal).ok_or("event not found in calendar data")?,
        Some(k) => match find_override(cal, k, local) {
            Some(i) => i,
            None => {
                let master_index = find_master(cal).ok_or("series not found in calendar data")?;
                let master = cal.children[master_index].clone();
                let start_prop = master.prop("DTSTART").ok_or("series has no start")?;
                let start = parse_moment(start_prop, cal, local).ok_or("series has an unreadable start")?;
                let span = event_span(&master, start, cal, local);

                let mut over = master;
                over.remove("RRULE");
                over.remove("RDATE");
                over.remove("EXDATE");
                over.set(start.write_like(k, local, "RECURRENCE-ID"));
                over.set(start.write_like(k, local, "DTSTART"));
                over.remove("DURATION");
                over.set(start.write_like(k + span, local, "DTEND"));
                cal.children.push(over);
                cal.children.len() - 1
            }
        },
    };
    let ev = &mut cal.children[index];
    apply_fields(ev, patch);
    bump_sequence(ev);
    stamp(ev, now);
    Ok(())
}

/// Removes one occurrence from a series, including any override it had.
pub fn exclude_occurrence(cal: &mut Component, key: i64, now: DateTime<Utc>, local: Tz) -> Result<(), String> {
    if let Some(i) = find_override(cal, key, local) {
        cal.children.remove(i);
    }
    let Some(index) = find_master(cal) else {
        // Only this one occurrence was ever shared with us.
        return Ok(());
    };
    let start_prop = cal.children[index].prop("DTSTART").ok_or("series has no start")?;
    let start = parse_moment(start_prop, cal, local).ok_or("series has an unreadable start")?;
    let exdate = start.write_like(key, local, "EXDATE");
    let ev = &mut cal.children[index];
    ev.props.push(exdate);
    bump_sequence(ev);
    stamp(ev, now);
    Ok(())
}

pub fn has_events(cal: &Component) -> bool {
    cal.children.iter().any(|c| c.name == "VEVENT")
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono_tz::Europe::Berlin;

    fn ms(s: &str) -> i64 {
        DateTime::parse_from_rfc3339(s).unwrap().timestamp_millis()
    }

    fn cal(events: &str) -> Component {
        parse(&format!("BEGIN:VCALENDAR\r\nVERSION:2.0\r\n{events}END:VCALENDAR\r\n")).unwrap()
    }

    fn window() -> (i64, i64) {
        (ms("2026-01-01T00:00:00Z"), ms("2027-01-01T00:00:00Z"))
    }

    fn all(c: &Component) -> Vec<Instance> {
        let (a, b) = window();
        expand(c, a, b, Tz::UTC)
    }

    #[test]
    fn unfolds_and_unescapes() {
        let c = cal("BEGIN:VEVENT\r\nDTSTART:20260105T100000Z\r\nSUMMARY:Long\r\n  title\\, with comma\r\nDESCRIPTION:a\\nb\\;c\r\nEND:VEVENT\r\n");
        let i = &all(&c)[0];
        assert_eq!(i.title, "Long title, with comma");
        assert_eq!(i.notes, "a\nb;c");
    }

    #[test]
    fn accepts_bare_lf_and_quoted_params() {
        let c = parse("BEGIN:VCALENDAR\nBEGIN:VEVENT\nDTSTART:20260105T100000Z\nORGANIZER;CN=\"Doe: Jane; PhD\":mailto:j@x.com\nEND:VEVENT\nEND:VCALENDAR\n").unwrap();
        assert_eq!(all(&c)[0].organizer.as_deref(), Some("Doe: Jane; PhD"));
    }

    #[test]
    fn serialize_folds_long_lines_on_char_boundaries_and_round_trips() {
        let title = "日本語のとても長いイベントのタイトル".repeat(6);
        let mut c = new_event(
            "u1",
            &title,
            "",
            "line one\nline two; with, punctuation",
            When { all_day: false, start: ms("2026-03-02T09:00:00Z"), end: ms("2026-03-02T10:00:00Z") },
            Utc::now(),
        );
        c.props.push(Prop::new("X-TEST", "x"));
        let text = serialize(&c);
        for line in text.split("\r\n") {
            assert!(line.len() <= 75, "line too long: {} bytes", line.len());
        }
        let back = parse(&text).unwrap();
        let i = &all(&back)[0];
        assert_eq!(i.title, title);
        assert_eq!(i.notes, "line one\nline two; with, punctuation");
    }

    #[test]
    fn all_day_event_keeps_its_date_and_defaults_to_one_day() {
        let c = cal("BEGIN:VEVENT\r\nDTSTART;VALUE=DATE:20260310\r\nSUMMARY:Holiday\r\nEND:VEVENT\r\n");
        let i = &all(&c)[0];
        assert!(i.all_day);
        assert_eq!(i.start, ms("2026-03-10T00:00:00Z"));
        assert_eq!(i.end, ms("2026-03-11T00:00:00Z"));
    }

    #[test]
    fn zoned_time_converts_correctly_either_side_of_dst() {
        let winter = cal("BEGIN:VEVENT\r\nDTSTART;TZID=Europe/Berlin:20260115T090000\r\nDTEND;TZID=Europe/Berlin:20260115T100000\r\nEND:VEVENT\r\n");
        let summer = cal("BEGIN:VEVENT\r\nDTSTART;TZID=Europe/Berlin:20260715T090000\r\nDURATION:PT1H\r\nEND:VEVENT\r\n");
        assert_eq!(all(&winter)[0].start, ms("2026-01-15T08:00:00Z"));
        assert_eq!(all(&summer)[0].start, ms("2026-07-15T07:00:00Z"));
        assert_eq!(all(&summer)[0].end, ms("2026-07-15T08:00:00Z"));
    }

    #[test]
    fn resolves_vendor_windows_and_vtimezone_zone_ids() {
        let c = Component::default();
        assert_eq!(resolve_tz("/mozilla.org/20070129_1/Europe/Paris", &c), Some(chrono_tz::Europe::Paris));
        assert_eq!(resolve_tz("/freeassociation.sourceforge.net/Europe/Berlin", &c), Some(Berlin));
        assert_eq!(resolve_tz("W. Europe Standard Time", &c), Some(Berlin));
        let with_vtz = parse("BEGIN:VCALENDAR\r\nBEGIN:VTIMEZONE\r\nTZID:Custom Zone\r\nX-LIC-LOCATION:Asia/Tokyo\r\nEND:VTIMEZONE\r\nEND:VCALENDAR\r\n").unwrap();
        assert_eq!(resolve_tz("Custom Zone", &with_vtz), Some(chrono_tz::Asia::Tokyo));
    }

    #[test]
    fn unknown_zone_falls_back_to_local_rather_than_dropping_the_event() {
        let c = cal("BEGIN:VEVENT\r\nDTSTART;TZID=Nowhere/Land:20260115T090000\r\nEND:VEVENT\r\n");
        let (a, b) = window();
        assert_eq!(expand(&c, a, b, Berlin)[0].start, ms("2026-01-15T08:00:00Z"));
    }

    #[test]
    fn weekly_series_stays_on_wall_clock_across_dst() {
        // Berlin moves to summer time on 29 March 2026.
        let c = cal("BEGIN:VEVENT\r\nDTSTART;TZID=Europe/Berlin:20260323T090000\r\nDURATION:PT30M\r\nRRULE:FREQ=WEEKLY;COUNT=2\r\nEND:VEVENT\r\n");
        let got = all(&c);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].start, ms("2026-03-23T08:00:00Z"));
        assert_eq!(got[1].start, ms("2026-03-30T07:00:00Z"));
        assert!(got.iter().all(|i| i.recurring));
    }

    #[test]
    fn until_in_any_common_form_is_accepted() {
        for until in ["20260120", "20260120T090000", "20260120T235959Z"] {
            let c = cal(&format!("BEGIN:VEVENT\r\nDTSTART;TZID=Europe/Berlin:20260105T090000\r\nRRULE:FREQ=WEEKLY;UNTIL={until}\r\nEND:VEVENT\r\n"));
            assert_eq!(all(&c).len(), 3, "UNTIL={until}");
        }
    }

    #[test]
    fn yearly_all_day_series_expands_without_shifting_dates() {
        let c = cal("BEGIN:VEVENT\r\nDTSTART;VALUE=DATE:20200310\r\nRRULE:FREQ=YEARLY\r\nSUMMARY:Birthday\r\nEND:VEVENT\r\n");
        let got = all(&c);
        assert_eq!(got.len(), 1);
        assert!(got[0].all_day);
        assert_eq!(got[0].start, ms("2026-03-10T00:00:00Z"));
    }

    #[test]
    fn only_occurrences_inside_the_window_are_returned() {
        let c = cal("BEGIN:VEVENT\r\nDTSTART:20200101T100000Z\r\nDURATION:PT1H\r\nRRULE:FREQ=DAILY\r\nEND:VEVENT\r\n");
        let got = expand(&c, ms("2026-02-01T00:00:00Z"), ms("2026-02-08T00:00:00Z"), Tz::UTC);
        assert_eq!(got.len(), 7);
    }

    #[test]
    fn occurrence_running_into_the_window_is_included() {
        let c = cal("BEGIN:VEVENT\r\nDTSTART:20260131T230000Z\r\nDURATION:PT3H\r\nEND:VEVENT\r\n");
        assert_eq!(expand(&c, ms("2026-02-01T00:00:00Z"), ms("2026-02-02T00:00:00Z"), Tz::UTC).len(), 1);
    }

    #[test]
    fn exdate_and_rdate_are_respected() {
        let c = cal("BEGIN:VEVENT\r\nDTSTART:20260105T100000Z\r\nRRULE:FREQ=DAILY;COUNT=3\r\nEXDATE:20260106T100000Z\r\nRDATE:20260220T100000Z\r\nEND:VEVENT\r\n");
        let starts: Vec<_> = all(&c).iter().map(|i| i.start).collect();
        assert_eq!(
            starts,
            [ms("2026-01-05T10:00:00Z"), ms("2026-01-07T10:00:00Z"), ms("2026-02-20T10:00:00Z")]
        );
    }

    #[test]
    fn override_replaces_its_occurrence_even_when_moved() {
        let c = cal("BEGIN:VEVENT\r\nUID:a\r\nDTSTART:20260105T100000Z\r\nDURATION:PT1H\r\nRRULE:FREQ=DAILY;COUNT=2\r\nSUMMARY:Daily\r\nEND:VEVENT\r\nBEGIN:VEVENT\r\nUID:a\r\nRECURRENCE-ID:20260106T100000Z\r\nDTSTART:20260106T150000Z\r\nDURATION:PT1H\r\nSUMMARY:Moved\r\nEND:VEVENT\r\n");
        let got = all(&c);
        assert_eq!(got.len(), 2);
        assert_eq!(got[1].title, "Moved");
        assert_eq!(got[1].start, ms("2026-01-06T15:00:00Z"));
        // The key stays at the original slot so later edits find this override.
        assert_eq!(got[1].recurrence_key, Some(ms("2026-01-06T10:00:00Z")));
    }

    #[test]
    fn cancelled_override_and_cancelled_event_are_hidden() {
        let c = cal("BEGIN:VEVENT\r\nUID:a\r\nDTSTART:20260105T100000Z\r\nRRULE:FREQ=DAILY;COUNT=2\r\nEND:VEVENT\r\nBEGIN:VEVENT\r\nUID:a\r\nRECURRENCE-ID:20260106T100000Z\r\nDTSTART:20260106T100000Z\r\nSTATUS:CANCELLED\r\nEND:VEVENT\r\n");
        assert_eq!(all(&c).len(), 1);
        let gone = cal("BEGIN:VEVENT\r\nDTSTART:20260105T100000Z\r\nSTATUS:CANCELLED\r\nEND:VEVENT\r\n");
        assert_eq!(all(&gone).len(), 0);
    }

    #[test]
    fn single_occurrence_invitation_without_a_series_still_shows() {
        let c = cal("BEGIN:VEVENT\r\nUID:a\r\nRECURRENCE-ID:20260106T100000Z\r\nDTSTART:20260106T100000Z\r\nSUMMARY:Just one\r\nEND:VEVENT\r\n");
        let got = all(&c);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].title, "Just one");
    }

    #[test]
    fn a_bad_rule_shows_the_first_occurrence_instead_of_losing_the_event() {
        let c = cal("BEGIN:VEVENT\r\nDTSTART:20260105T100000Z\r\nRRULE:FREQ=NONSENSE\r\nSUMMARY:Odd\r\nEND:VEVENT\r\n");
        assert_eq!(all(&c)[0].title, "Odd");
    }

    #[test]
    fn duration_parsing() {
        assert_eq!(parse_duration("PT1H30M"), Some(Duration::minutes(90)));
        assert_eq!(parse_duration("P1DT2H"), Some(Duration::hours(26)));
        assert_eq!(parse_duration("P2W"), Some(Duration::days(14)));
        assert_eq!(parse_duration("-PT15M"), Some(Duration::minutes(-15)));
        assert_eq!(parse_duration("nonsense"), None);
    }

    #[test]
    fn missing_title_reads_as_busy_and_attendees_are_extracted() {
        let c = cal("BEGIN:VEVENT\r\nDTSTART:20260105T100000Z\r\nATTENDEE;CN=Ann;PARTSTAT=ACCEPTED:mailto:ann@x.com\r\nATTENDEE:mailto:bo@x.com\r\nEND:VEVENT\r\n");
        let i = &all(&c)[0];
        assert_eq!(i.title, "Busy");
        assert_eq!(i.attendees[0], Attendee { name: Some("Ann".into()), email: Some("ann@x.com".into()), status: Some("accepted".into()) });
        assert_eq!(i.attendees[1].email.as_deref(), Some("bo@x.com"));
    }

    #[test]
    fn meeting_link_found_in_description() {
        let c = cal("BEGIN:VEVENT\r\nDTSTART:20260105T100000Z\r\nDESCRIPTION:Join https://acme.zoom.us/j/1\r\nEND:VEVENT\r\n");
        assert_eq!(all(&c)[0].meeting_url.as_deref(), Some("https://acme.zoom.us/j/1"));
    }

    #[test]
    fn patch_preserves_properties_and_children_it_does_not_understand() {
        let mut c = cal("BEGIN:VEVENT\r\nUID:a\r\nDTSTART:20260105T100000Z\r\nDTEND:20260105T110000Z\r\nSUMMARY:Old\r\nX-VENDOR-THING:keep me\r\nATTENDEE;CN=Ann:mailto:ann@x.com\r\nSEQUENCE:4\r\nBEGIN:VALARM\r\nACTION:DISPLAY\r\nTRIGGER:-PT10M\r\nEND:VALARM\r\nEND:VEVENT\r\n");
        let patch = EventPatch { title: Some("New".into()), ..Default::default() };
        apply_patch(&mut c, None, &patch, Utc::now(), Tz::UTC).unwrap();
        let text = serialize(&c);
        assert!(text.contains("SUMMARY:New"));
        assert!(text.contains("X-VENDOR-THING:keep me"));
        assert!(text.contains("ATTENDEE;CN=Ann:mailto:ann@x.com"));
        assert!(text.contains("BEGIN:VALARM"));
        assert!(text.contains("SEQUENCE:5"));
        assert!(text.contains("DTSTART:20260105T100000Z"));
    }

    #[test]
    fn patch_can_clear_a_field_and_switch_to_all_day() {
        let mut c = cal("BEGIN:VEVENT\r\nDTSTART:20260105T100000Z\r\nDURATION:PT1H\r\nLOCATION:Room\r\nEND:VEVENT\r\n");
        let patch = EventPatch {
            location: Some(String::new()),
            when: Some(When { all_day: true, start: ms("2026-01-05T00:00:00Z"), end: ms("2026-01-06T00:00:00Z") }),
            ..Default::default()
        };
        apply_patch(&mut c, None, &patch, Utc::now(), Tz::UTC).unwrap();
        let text = serialize(&c);
        assert!(!text.contains("LOCATION"));
        assert!(!text.contains("DURATION"));
        assert!(text.contains("DTSTART;VALUE=DATE:20260105"));
        assert!(text.contains("DTEND;VALUE=DATE:20260106"));
    }

    #[test]
    fn editing_one_occurrence_creates_an_override_and_leaves_the_series_intact() {
        let mut c = cal("BEGIN:VEVENT\r\nUID:a\r\nDTSTART;TZID=Europe/Berlin:20260105T090000\r\nDURATION:PT1H\r\nRRULE:FREQ=DAILY;COUNT=3\r\nSUMMARY:Daily\r\nX-KEEP:yes\r\nEND:VEVENT\r\n");
        let key = ms("2026-01-06T08:00:00Z");
        let patch = EventPatch { title: Some("Special".into()), ..Default::default() };
        apply_patch(&mut c, Some(key), &patch, Utc::now(), Berlin).unwrap();

        let text = serialize(&c);
        let reparsed = parse(&text).unwrap();
        let got = expand(&reparsed, window().0, window().1, Berlin);
        assert_eq!(got.iter().map(|i| i.title.as_str()).collect::<Vec<_>>(), ["Daily", "Special", "Daily"]);
        assert_eq!(got[1].start, key);
        assert_eq!(got[1].end, key + 3_600_000);
        assert!(text.contains("RECURRENCE-ID;TZID=Europe/Berlin:20260106T090000"));
        // The override must not itself repeat.
        assert_eq!(text.matches("RRULE").count(), 1);
        assert_eq!(text.matches("X-KEEP:yes").count(), 2);
    }

    #[test]
    fn editing_an_existing_override_updates_it_in_place() {
        let mut c = cal("BEGIN:VEVENT\r\nUID:a\r\nDTSTART:20260105T100000Z\r\nRRULE:FREQ=DAILY;COUNT=2\r\nEND:VEVENT\r\nBEGIN:VEVENT\r\nUID:a\r\nRECURRENCE-ID:20260106T100000Z\r\nDTSTART:20260106T100000Z\r\nSUMMARY:One\r\nEND:VEVENT\r\n");
        let patch = EventPatch { title: Some("Two".into()), ..Default::default() };
        apply_patch(&mut c, Some(ms("2026-01-06T10:00:00Z")), &patch, Utc::now(), Tz::UTC).unwrap();
        assert_eq!(c.children.len(), 2);
        assert_eq!(all(&c)[1].title, "Two");
    }

    #[test]
    fn moving_one_occurrence_keeps_the_original_slot_as_its_key() {
        let mut c = cal("BEGIN:VEVENT\r\nUID:a\r\nDTSTART:20260105T100000Z\r\nDURATION:PT1H\r\nRRULE:FREQ=DAILY;COUNT=2\r\nEND:VEVENT\r\n");
        let key = ms("2026-01-06T10:00:00Z");
        let when = When { all_day: false, start: ms("2026-01-06T14:00:00Z"), end: ms("2026-01-06T15:00:00Z") };
        apply_patch(&mut c, Some(key), &EventPatch { when: Some(when), ..Default::default() }, Utc::now(), Tz::UTC).unwrap();
        let got = all(&parse(&serialize(&c)).unwrap());
        assert_eq!(got[1].start, when.start);
        assert_eq!(got[1].recurrence_key, Some(key));
    }

    #[test]
    fn deleting_one_occurrence_adds_a_matching_exdate() {
        let mut c = cal("BEGIN:VEVENT\r\nUID:a\r\nDTSTART;TZID=Europe/Berlin:20260105T090000\r\nRRULE:FREQ=DAILY;COUNT=3\r\nEND:VEVENT\r\n");
        exclude_occurrence(&mut c, ms("2026-01-06T08:00:00Z"), Utc::now(), Berlin).unwrap();
        let text = serialize(&c);
        assert!(text.contains("EXDATE;TZID=Europe/Berlin:20260106T090000"));
        assert_eq!(expand(&parse(&text).unwrap(), window().0, window().1, Berlin).len(), 2);
    }

    #[test]
    fn deleting_an_all_day_occurrence_uses_a_date_exdate() {
        let mut c = cal("BEGIN:VEVENT\r\nUID:a\r\nDTSTART;VALUE=DATE:20260105\r\nRRULE:FREQ=DAILY;COUNT=3\r\nEND:VEVENT\r\n");
        exclude_occurrence(&mut c, ms("2026-01-06T00:00:00Z"), Utc::now(), Tz::UTC).unwrap();
        assert!(serialize(&c).contains("EXDATE;VALUE=DATE:20260106"));
        assert_eq!(all(&c).len(), 2);
    }

    #[test]
    fn deleting_an_overridden_occurrence_removes_the_override_too() {
        let mut c = cal("BEGIN:VEVENT\r\nUID:a\r\nDTSTART:20260105T100000Z\r\nRRULE:FREQ=DAILY;COUNT=2\r\nEND:VEVENT\r\nBEGIN:VEVENT\r\nUID:a\r\nRECURRENCE-ID:20260106T100000Z\r\nDTSTART:20260106T150000Z\r\nEND:VEVENT\r\n");
        exclude_occurrence(&mut c, ms("2026-01-06T10:00:00Z"), Utc::now(), Tz::UTC).unwrap();
        assert_eq!(c.children.len(), 1);
        assert_eq!(all(&c).len(), 1);
    }

    #[test]
    fn garbage_input_is_an_error_not_a_panic() {
        assert!(parse("not a calendar").is_err());
        assert!(parse("").is_err());
        assert!(parse("END:VEVENT").is_err());
        let c = parse("BEGIN:VCALENDAR\r\nBROKEN;NOEQUALS\r\nX;A=\"unterminated:v\r\nBEGIN:VEVENT\r\nDTSTART:garbage\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n").unwrap();
        assert!(all(&c).is_empty());
    }
}
