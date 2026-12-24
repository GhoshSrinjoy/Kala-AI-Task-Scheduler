//! The floating chat window: a small local header above the real chatgpt.com or
//! claude.ai. Sign-in happens on the sites themselves and persists in the webview
//! profile, so no API key or password ever reaches this app.
//!
//! The sites are remote content, so their webviews are excluded from every
//! capability and refused again in `lib.rs`'s invoke handler.

use crate::agenda;
use crate::error::{AppError, Result};
use crate::ical;
use crate::state::AppState;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};
use tauri::webview::{NewWindowResponse, WebviewBuilder};
use tauri::window::WindowBuilder;
use tauri::{
    AppHandle, Emitter, LogicalPosition, LogicalSize, Manager, PhysicalPosition, WebviewUrl, Window, WindowEvent, Wry,
};
use tauri_plugin_clipboard_manager::ClipboardExt;
use tauri_plugin_opener::OpenerExt;

pub const WINDOW: &str = "chat";
pub const SHELL: &str = "chat-shell";
const EVENT_STATE: &str = "chat-state";

const HEADER_HEIGHT: f64 = 44.0;
const DEFAULT_SIZE: (f64, f64) = (430.0, 680.0);
const MIN_SIZE: (f64, f64) = (340.0, 420.0);
const COLLAPSED_WIDTH: f64 = 300.0;
const SCREEN_MARGIN: f64 = 24.0;
const AGENDA_DAYS: i64 = 7;

/// WKWebView leaves the product token off its user agent, which sites read as an
/// unsupported browser. This names the engine it really is.
#[cfg(target_os = "macos")]
const MAC_USER_AGENT: &str =
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.5 Safari/605.1.15";

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Site {
    Chatgpt,
    Claude,
}

const SITES: [Site; 2] = [Site::Chatgpt, Site::Claude];

impl Site {
    fn label(self) -> &'static str {
        match self {
            Site::Chatgpt => "chat-site-chatgpt",
            Site::Claude => "chat-site-claude",
        }
    }

    fn home(self) -> &'static str {
        match self {
            Site::Chatgpt => "https://chatgpt.com/",
            Site::Claude => "https://claude.ai/",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatSnapshot {
    pub site: Site,
    pub collapsed: bool,
}

struct Inner {
    site: Site,
    collapsed: bool,
    expanded_size: (f64, f64),
    last_position: Option<PhysicalPosition<i32>>,
}

pub struct ChatState(Mutex<Inner>);

impl Default for ChatState {
    fn default() -> Self {
        ChatState(Mutex::new(Inner {
            site: Site::Chatgpt,
            collapsed: false,
            expanded_size: DEFAULT_SIZE,
            last_position: None,
        }))
    }
}

impl ChatState {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn snapshot(&self) -> ChatSnapshot {
        let inner = self.lock();
        ChatSnapshot { site: inner.site, collapsed: inner.collapsed }
    }
}

/// Sign-in popups have to stay attached to the page that opened them.
fn is_sign_in_host(url: &url::Url) -> bool {
    const HOSTS: [&str; 7] = [
        "accounts.google.com",
        "appleid.apple.com",
        "login.microsoftonline.com",
        "login.live.com",
        "auth.openai.com",
        "chatgpt.com",
        "claude.ai",
    ];
    url.scheme() == "https" && url.host_str().is_some_and(|h| HOSTS.contains(&h))
}

fn is_web_url(url: &url::Url) -> bool {
    matches!(url.scheme(), "http" | "https")
}

pub fn open_external(app: &AppHandle, url: &str) {
    if let Err(e) = app.opener().open_url(url, None::<&str>) {
        log::warn!("couldn't open a link in the browser: {e}");
    }
}

fn site_webview(app: &AppHandle, site: Site) -> Result<WebviewBuilder<Wry>> {
    let home = url::Url::parse(site.home())?;
    let handle = app.clone();
    let builder = WebviewBuilder::new(site.label(), WebviewUrl::External(home)).on_new_window(move |url, _features| {
        if is_sign_in_host(&url) {
            NewWindowResponse::Allow
        } else {
            // Ordinary links leave the small window for the real browser.
            if is_web_url(&url) {
                open_external(&handle, url.as_str());
            }
            NewWindowResponse::Deny
        }
    });
    #[cfg(target_os = "macos")]
    let builder = builder.user_agent(MAC_USER_AGENT);
    Ok(builder)
}

fn logical_inner_size(window: &Window) -> Result<(f64, f64)> {
    let scale = window.scale_factor()?;
    let size = window.inner_size()?.to_logical::<f64>(scale);
    Ok((size.width, size.height))
}

fn layout(window: &Window) -> Result<()> {
    let app = window.app_handle();
    let (width, height) = logical_inner_size(window)?;
    if let Some(shell) = app.get_webview(SHELL) {
        shell.set_position(LogicalPosition::new(0.0, 0.0))?;
        shell.set_size(LogicalSize::new(width, HEADER_HEIGHT))?;
    }
    for site in SITES {
        if let Some(webview) = app.get_webview(site.label()) {
            webview.set_position(LogicalPosition::new(0.0, HEADER_HEIGHT))?;
            webview.set_size(LogicalSize::new(width, (height - HEADER_HEIGHT).max(1.0)))?;
        }
    }
    Ok(())
}

fn show_site(app: &AppHandle, window: &Window, site: Site) -> Result<()> {
    for other in SITES.into_iter().filter(|s| *s != site) {
        if let Some(webview) = app.get_webview(other.label()) {
            webview.hide()?;
        }
    }
    match app.get_webview(site.label()) {
        Some(webview) => {
            webview.show()?;
            webview.set_focus()?;
        }
        // Built on first use: a site nobody opens costs no memory.
        None => {
            let (width, height) = logical_inner_size(window)?;
            window.add_child(
                site_webview(app, site)?,
                LogicalPosition::new(0.0, HEADER_HEIGHT),
                LogicalSize::new(width, (height - HEADER_HEIGHT).max(1.0)),
            )?;
        }
    }
    Ok(())
}

fn hide_sites(app: &AppHandle) -> Result<()> {
    for site in SITES {
        if let Some(webview) = app.get_webview(site.label()) {
            webview.hide()?;
        }
    }
    Ok(())
}

fn publish(app: &AppHandle) {
    let snapshot = app.state::<ChatState>().snapshot();
    let _ = app.emit(EVENT_STATE, snapshot);
}

/// The corner of whichever screen the calendar is on.
fn default_position(app: &AppHandle, window: &Window, size: (f64, f64)) -> Result<Option<PhysicalPosition<i32>>> {
    let beside_calendar = app.get_webview_window("main").and_then(|w| w.current_monitor().ok().flatten());
    let monitor = match beside_calendar {
        Some(m) => Some(m),
        None => window.primary_monitor()?,
    };
    let Some(monitor) = monitor else { return Ok(None) };
    let scale = monitor.scale_factor();
    let area = monitor.work_area();
    let right = area.position.x + area.size.width as i32;
    let bottom = area.position.y + area.size.height as i32;
    Ok(Some(PhysicalPosition::new(
        right - ((size.0 + SCREEN_MARGIN) * scale) as i32,
        bottom - ((size.1 + SCREEN_MARGIN) * scale) as i32,
    )))
}

fn create_window(app: &AppHandle) -> Result<Window> {
    let size = app.state::<ChatState>().lock().expanded_size;
    let builder = WindowBuilder::new(app, WINDOW)
        .title("Kala Chat")
        .inner_size(size.0, size.1)
        .min_inner_size(MIN_SIZE.0, MIN_SIZE.1)
        .always_on_top(true)
        .maximizable(false)
        .visible(false);
    #[cfg(target_os = "macos")]
    let builder = builder.title_bar_style(tauri::TitleBarStyle::Overlay).hidden_title(true);
    #[cfg(not(target_os = "macos"))]
    let builder = builder.decorations(false).shadow(true);
    let window = builder.build()?;

    let saved = app.state::<ChatState>().lock().last_position;
    let position = match saved {
        Some(p) => Some(p),
        None => default_position(app, &window, size)?,
    };
    if let Some(position) = position {
        window.set_position(position)?;
    }

    let handle = app.clone();
    let tracked = window.clone();
    window.on_window_event(move |event| match event {
        WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
            if let Err(e) = layout(&tracked) {
                log::warn!("chat layout failed: {e}");
            }
        }
        WindowEvent::CloseRequested { .. } => {
            let position = tracked.outer_position().ok();
            let size = logical_inner_size(&tracked).ok();
            let state = handle.state::<ChatState>();
            let mut inner = state.lock();
            // Collapsed, these would describe the pill, not the window.
            if !inner.collapsed {
                inner.last_position = position;
                inner.expanded_size = size.unwrap_or(inner.expanded_size);
            }
            inner.collapsed = false;
        }
        _ => {}
    });

    let (width, _) = logical_inner_size(&window)?;
    let shell = window.add_child(
        WebviewBuilder::new(SHELL, WebviewUrl::App("chat.html".into())),
        LogicalPosition::new(0.0, 0.0),
        LogicalSize::new(width, HEADER_HEIGHT),
    )?;
    #[cfg(all(unix, not(target_os = "macos")))]
    pin_header_in_gtk_box(&shell)?;
    #[cfg(not(all(unix, not(target_os = "macos"))))]
    let _ = shell;
    Ok(window)
}

/// GTK child webviews are packed into a box that shares the space between them,
/// and position and size requests are ignored. So the box does the layout: the
/// header keeps a fixed height and whichever site is showing fills the rest.
#[cfg(all(unix, not(target_os = "macos")))]
fn pin_header_in_gtk_box(shell: &tauri::Webview<Wry>) -> Result<()> {
    use gtk::prelude::*;
    shell.with_webview(|platform| {
        let widget = platform.inner();
        widget.set_size_request(-1, HEADER_HEIGHT as i32);
        if let Some(parent) = widget.parent().and_then(|p| p.downcast::<gtk::Box>().ok()) {
            parent.set_child_packing(&widget, false, true, 0, gtk::PackType::Start);
        }
    })?;
    Ok(())
}

/// Opens the window, or closes it if it's already up.
pub fn toggle(app: &AppHandle) -> Result<()> {
    if let Some(window) = app.get_window(WINDOW) {
        window.close()?;
        return Ok(());
    }
    let window = create_window(app)?;
    let site = app.state::<ChatState>().snapshot().site;
    show_site(app, &window, site)?;
    window.show()?;
    window.set_focus()?;
    publish(app);
    Ok(())
}

pub fn select(app: &AppHandle, site: Site) -> Result<ChatSnapshot> {
    let window = app.get_window(WINDOW).ok_or(AppError::NotFound)?;
    let (collapsed, already_showing) = {
        let state = app.state::<ChatState>();
        let mut inner = state.lock();
        let already_showing = inner.site == site && !inner.collapsed;
        inner.site = site;
        (inner.collapsed, already_showing)
    };
    // Clicking the tab already showing goes back to that site's home page, the
    // one way out if a link navigated the small window somewhere odd.
    if already_showing {
        if let Some(webview) = app.get_webview(site.label()) {
            webview.navigate(url::Url::parse(site.home())?)?;
        }
    }
    if collapsed {
        set_collapsed(app, false)?;
    } else {
        show_site(app, &window, site)?;
    }
    publish(app);
    Ok(app.state::<ChatState>().snapshot())
}

/// The bottom-right corner stays put, so a pill parked in the screen corner
/// opens upward instead of off the edge of the display.
pub fn set_collapsed(app: &AppHandle, collapsed: bool) -> Result<ChatSnapshot> {
    let window = app.get_window(WINDOW).ok_or(AppError::NotFound)?;
    let state = app.state::<ChatState>();
    let current = state.snapshot();
    if current.collapsed == collapsed {
        return Ok(current);
    }
    let scale = window.scale_factor()?;
    let (width, height) = logical_inner_size(&window)?;
    let position = window.outer_position()?;

    let (new_width, new_height) = if collapsed {
        state.lock().expanded_size = (width, height);
        hide_sites(app)?;
        window.set_min_size(None::<LogicalSize<f64>>)?;
        (COLLAPSED_WIDTH, HEADER_HEIGHT)
    } else {
        window.set_resizable(true)?;
        window.set_min_size(Some(LogicalSize::new(MIN_SIZE.0, MIN_SIZE.1)))?;
        state.lock().expanded_size
    };

    let x = position.x + ((width - new_width) * scale) as i32;
    let y = position.y + ((height - new_height) * scale) as i32;
    window.set_size(LogicalSize::new(new_width, new_height))?;
    window.set_position(clamp_to_screen(&window, PhysicalPosition::new(x, y), (new_width, new_height), scale)?)?;

    state.lock().collapsed = collapsed;
    if collapsed {
        // A non-resizable GTK window shrinks to its content's minimum, which
        // would crush the pill, so on Linux it simply stays resizable.
        #[cfg(not(all(unix, not(target_os = "macos"))))]
        window.set_resizable(false)?;
    } else {
        show_site(app, &window, state.snapshot().site)?;
    }
    layout(&window)?;
    publish(app);
    Ok(state.snapshot())
}

fn clamp_to_screen(window: &Window, at: PhysicalPosition<i32>, size: (f64, f64), scale: f64) -> Result<PhysicalPosition<i32>> {
    let monitor = match window.current_monitor()? {
        Some(m) => Some(m),
        None => window.primary_monitor()?,
    };
    let Some(monitor) = monitor else { return Ok(at) };
    let area = monitor.work_area();
    let (min_x, min_y) = (area.position.x, area.position.y);
    let max_x = (min_x + area.size.width as i32 - (size.0 * scale) as i32).max(min_x);
    let max_y = (min_y + area.size.height as i32 - (size.1 * scale) as i32).max(min_y);
    Ok(PhysicalPosition::new(at.x.clamp(min_x, max_x), at.y.clamp(min_y, max_y)))
}

pub fn close(app: &AppHandle) -> Result<()> {
    if let Some(window) = app.get_window(WINDOW) {
        window.close()?;
    }
    Ok(())
}

pub fn open_site_externally(app: &AppHandle) -> Result<()> {
    let site = app.state::<ChatState>().snapshot().site;
    let url = app
        .get_webview(site.label())
        .and_then(|w| w.url().ok())
        .filter(is_web_url)
        .map_or_else(|| site.home().to_string(), |u| u.to_string());
    open_external(app, &url);
    Ok(())
}

/// Puts the composer's text in place without pressing send, so the person sees
/// exactly what would leave the app and decides whether it does. If a site
/// redesign defeats the selector, the clipboard copy still works.
fn insert_script(text: &str) -> String {
    let payload = serde_json::to_string(&format!("{text}\n")).unwrap_or_else(|_| "\"\"".into());
    format!(
        r#"(function(t){{
  var e = document.querySelector('#prompt-textarea, [data-testid="chat-input"], div.ProseMirror[contenteditable="true"], textarea');
  if (!e) return;
  e.focus();
  if (e.tagName === 'TEXTAREA') {{
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(e, t);
    e.dispatchEvent(new Event('input', {{ bubbles: true }}));
  }} else {{
    document.execCommand('insertText', false, t);
  }}
}})({payload});"#
    )
}

pub fn share_agenda(app: &AppHandle) -> Result<()> {
    let state = app.state::<Arc<AppState>>();
    let tz = ical::local_tz();
    let (start, from, to) = agenda::query_range(Utc::now(), AGENDA_DAYS, tz);
    let events = state.db.events_in_range(from, to)?;
    let text = agenda::agenda_text(&events, start, AGENDA_DAYS, tz);
    app.clipboard().write_text(text.clone()).map_err(|e| AppError::msg(e.to_string()))?;
    if app.state::<ChatState>().snapshot().collapsed {
        set_collapsed(app, false)?;
    }
    let site = app.state::<ChatState>().snapshot().site;
    if let Some(webview) = app.get_webview(site.label()) {
        webview.set_focus()?;
        webview.eval(insert_script(&text))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u(s: &str) -> url::Url {
        url::Url::parse(s).unwrap()
    }

    #[test]
    fn only_https_sign_in_hosts_may_open_popups() {
        assert!(is_sign_in_host(&u("https://accounts.google.com/o/oauth2/auth")));
        assert!(is_sign_in_host(&u("https://auth.openai.com/authorize")));
        assert!(!is_sign_in_host(&u("https://example.com/")));
        assert!(!is_sign_in_host(&u("http://accounts.google.com/")));
        assert!(!is_sign_in_host(&u("https://accounts.google.com.evil.example/")));
    }

    #[test]
    fn only_web_links_are_handed_to_the_browser() {
        assert!(is_web_url(&u("https://example.com/")));
        assert!(is_web_url(&u("http://example.com/")));
        assert!(!is_web_url(&u("file:///etc/passwd")));
        assert!(!is_web_url(&u("javascript:alert(1)")));
        assert!(!is_web_url(&u("ms-msdt:/id")));
    }

    #[test]
    fn insert_script_cannot_be_broken_out_of_by_event_text() {
        let script = insert_script(r#"');alert(1);//"</script> <img src=x onerror=alert(1)>"#);
        // The text only ever appears as one JSON string argument.
        let start = script.rfind("})(").unwrap() + 3;
        let arg = script[start..].strip_suffix(");").unwrap();
        let round_trip: String = serde_json::from_str(arg).unwrap();
        assert!(round_trip.contains("onerror"));
    }

    #[test]
    fn the_script_never_submits() {
        let script = insert_script("x").to_lowercase();
        assert!(!script.contains("click"));
        assert!(!script.contains("submit"));
        assert!(!script.contains("keydown"));
    }
}
