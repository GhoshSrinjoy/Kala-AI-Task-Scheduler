//! Event text comes from whoever sent the invite, so it is treated as untrusted:
//! HTML is reduced to plain text here and the UI only ever renders text nodes.

const MEETING_HOSTS: [&str; 9] = [
    "zoom.us",
    "teams.microsoft.com",
    "teams.live.com",
    "meet.google.com",
    "webex.com",
    "whereby.com",
    "gotomeet.me",
    "goto.com",
    "chime.aws",
];

pub fn html_to_text(input: &str) -> String {
    if !input.contains('<') && !input.contains('&') {
        return input.trim().to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    let mut pending_href: Option<String> = None;
    while let Some(lt) = rest.find('<') {
        out.push_str(&decode_entities(&rest[..lt]));
        let after = &rest[lt + 1..];
        let looks_like_tag = after.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '/' || c == '!');
        let Some(gt) = after.find('>').filter(|_| looks_like_tag) else {
            // A bare "<" as in "a < b" is just text.
            out.push('<');
            rest = after;
            continue;
        };
        let tag = &after[..gt];
        let name: String = tag
            .trim_start_matches('/')
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .collect::<String>()
            .to_ascii_lowercase();
        let closing = tag.starts_with('/');
        rest = &after[gt + 1..];
        match name.as_str() {
            "br" | "p" | "div" | "tr" | "ul" | "ol" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => out.push('\n'),
            "li" if !closing => out.push_str("\n• "),
            "a" if !closing => pending_href = attribute(tag, "href"),
            "a" => {
                if let Some(href) = pending_href.take() {
                    let label = out.rsplit('\n').next().unwrap_or("");
                    if !label.contains(&href) && (href.starts_with("http://") || href.starts_with("https://")) {
                        out.push_str(&format!(" ({href})"));
                    }
                }
            }
            "style" | "script" if !closing => {
                // Their contents are not text.
                let end = format!("</{name}");
                let lower = rest.to_ascii_lowercase();
                rest = lower.find(&end).map_or("", |i| &rest[i..]);
            }
            _ => {}
        }
    }
    out.push_str(&decode_entities(rest));
    tidy(&out)
}

fn attribute(tag: &str, name: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    let at = lower.find(&format!("{name}="))? + name.len() + 1;
    let value = &tag[at..];
    let (quote, value) = match value.chars().next()? {
        q @ ('"' | '\'') => (Some(q), &value[1..]),
        _ => (None, value),
    };
    let end = match quote {
        Some(q) => value.find(q)?,
        None => value.find(char::is_whitespace).unwrap_or(value.len()),
    };
    Some(decode_entities(&value[..end]))
}

fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        let decoded = after.find(';').filter(|&i| i <= 10).and_then(|semi| {
            let entity = &after[..semi];
            let ch = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some(' '),
                _ => entity
                    .strip_prefix("#x")
                    .or_else(|| entity.strip_prefix("#X"))
                    .and_then(|h| u32::from_str_radix(h, 16).ok())
                    .or_else(|| entity.strip_prefix('#').and_then(|d| d.parse().ok()))
                    .and_then(char::from_u32),
            };
            ch.map(|c| (c, semi))
        });
        match decoded {
            Some((c, semi)) => {
                out.push(c);
                rest = &after[semi + 1..];
            }
            None => {
                out.push('&');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

fn tidy(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut blanks = 0;
    for line in s.lines().map(str::trim_end) {
        if line.trim().is_empty() {
            blanks += 1;
            if blanks > 1 {
                continue;
            }
        } else {
            blanks = 0;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.trim().to_string()
}

/// Finds the first join link for a known conferencing service, skipping any
/// link whose host merely contains one of those names.
pub fn find_meeting_url(texts: &[&str]) -> Option<String> {
    for text in texts {
        for token in text.split(|c: char| c.is_whitespace() || matches!(c, '<' | '>' | '"' | '\'' | '(' | ')')) {
            let token = token.trim_end_matches(['.', ',', ';']);
            if !token.starts_with("https://") {
                continue;
            }
            let Ok(url) = url::Url::parse(token) else { continue };
            let Some(host) = url.host_str() else { continue };
            let known = MEETING_HOSTS.iter().any(|h| host == *h || host.ends_with(&format!(".{h}")));
            if known {
                return Some(token.to_string());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_text_passes_through() {
        assert_eq!(html_to_text("  just text  "), "just text");
    }

    #[test]
    fn line_breaks_and_lists_survive() {
        assert_eq!(html_to_text("one<br>two<p>three</p>"), "one\ntwo\nthree");
        assert_eq!(html_to_text("<ul><li>a</li><li>b</li></ul>"), "• a\n• b");
    }

    #[test]
    fn links_keep_their_target() {
        assert_eq!(
            html_to_text(r#"<a href="https://x.com/a">Agenda</a>"#),
            "Agenda (https://x.com/a)"
        );
        assert_eq!(html_to_text(r#"<a href="https://x.com">https://x.com</a>"#), "https://x.com");
    }

    #[test]
    fn scripts_and_dangerous_links_do_not_leak_through() {
        assert_eq!(html_to_text("a<script>alert(1)</script>b"), "ab");
        assert_eq!(html_to_text("<style>p{color:red}</style>hi"), "hi");
        assert_eq!(html_to_text(r#"<a href="javascript:alert(1)">x</a>"#), "x");
    }

    #[test]
    fn entities_decode_and_stray_symbols_are_kept() {
        assert_eq!(html_to_text("Q&amp;A &#8211; 5 &lt; 6 &nbsp;"), "Q&A – 5 < 6");
        assert_eq!(html_to_text("a < b & c"), "a < b & c");
    }

    #[test]
    fn multibyte_text_around_tags_does_not_panic() {
        assert_eq!(html_to_text("日本語<br>テキスト"), "日本語\nテキスト");
        assert_eq!(html_to_text("<style>é</style>ü"), "ü");
    }

    #[test]
    fn meeting_links_are_detected_by_real_host() {
        assert_eq!(
            find_meeting_url(&["Join: https://acme.zoom.us/j/123?pwd=x. Thanks"]).as_deref(),
            Some("https://acme.zoom.us/j/123?pwd=x")
        );
        assert_eq!(
            find_meeting_url(&["", "https://teams.microsoft.com/l/meetup-join/abc"]).as_deref(),
            Some("https://teams.microsoft.com/l/meetup-join/abc")
        );
    }

    #[test]
    fn lookalike_hosts_and_plain_http_are_not_meeting_links() {
        assert_eq!(find_meeting_url(&["https://zoom.us.evil.example/j/1"]), None);
        assert_eq!(find_meeting_url(&["https://notzoom.us/j/1"]), None);
        assert_eq!(find_meeting_url(&["http://zoom.us/j/1"]), None);
    }
}
