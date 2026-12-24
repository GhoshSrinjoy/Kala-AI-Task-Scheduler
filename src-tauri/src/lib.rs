pub mod agenda;
pub mod chat;
pub mod commands;
pub mod db;
pub mod error;
pub mod ical;
pub mod model;
pub mod oauth;
pub mod providers;
pub mod state;
pub mod sync;
pub mod text;
pub mod vault;

use state::AppState;
use std::sync::Arc;
use std::time::Duration;
use tauri::{AppHandle, Manager, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use tauri_plugin_window_state::StateFlags;

const MAIN_WINDOW: &str = "main";
const SHOW_ANYWAY_AFTER: Duration = Duration::from_secs(4);

/// The app's own origin on each platform, plus the dev server.
fn is_app_url(url: &url::Url) -> bool {
    let host = url.host_str().unwrap_or_default();
    match url.scheme() {
        "tauri" => host == "localhost",
        "http" | "https" => {
            host == "tauri.localhost" || (cfg!(debug_assertions) && host == "localhost" && url.port() == Some(1420))
        }
        _ => false,
    }
}

fn build_main_window(app: &AppHandle) -> tauri::Result<()> {
    let handle = app.clone();
    let builder = WebviewWindowBuilder::new(app, MAIN_WINDOW, WebviewUrl::App("index.html".into()))
        .title("Kala")
        .inner_size(1180.0, 760.0)
        .min_inner_size(760.0, 500.0)
        .visible(false)
        // The calendar page holds the keys to every command, so it may never
        // navigate away from the app's own bundled files.
        .on_navigation(move |url| {
            if is_app_url(url) {
                return true;
            }
            if matches!(url.scheme(), "http" | "https") {
                chat::open_external(&handle, url.as_str());
            }
            false
        });
    #[cfg(target_os = "macos")]
    let builder = builder
        .title_bar_style(tauri::TitleBarStyle::Overlay)
        .hidden_title(true)
        .traffic_light_position(tauri::LogicalPosition::new(18.0, 20.0));
    #[cfg(not(target_os = "macos"))]
    let builder = builder.decorations(false).shadow(true);
    let window = builder.build()?;

    let handle = app.clone();
    window.on_window_event(move |event| match event {
        WindowEvent::CloseRequested { .. } => handle.exit(0),
        WindowEvent::Focused(true) => sync::sync_if_stale(&handle),
        _ => {}
    });
    Ok(())
}

pub fn run() {
    let commands: Box<dyn Fn(tauri::ipc::Invoke<tauri::Wry>) -> bool + Send + Sync> = Box::new(tauri::generate_handler![
        commands::app_ready,
        commands::get_state,
        commands::list_events,
        commands::search_events,
        commands::create_event,
        commands::update_event,
        commands::delete_event,
        commands::set_calendar_visible,
        commands::set_calendar_color,
        commands::sync_now,
        commands::get_oauth_config,
        commands::set_oauth_config,
        commands::connect_oauth,
        commands::cancel_oauth,
        commands::connect_caldav,
        commands::remove_account,
        commands::open_url,
        commands::chat_toggle,
        commands::chat_state,
        commands::chat_select,
        commands::chat_set_collapsed,
        commands::chat_close,
        commands::chat_open_external,
        commands::chat_share_agenda,
    ]);

    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.get_webview_window(MAIN_WINDOW) {
                let _ = window.unminimize();
                let _ = window.show();
                let _ = window.set_focus();
            }
        }))
        .plugin(
            tauri_plugin_log::Builder::new()
                .level(log::LevelFilter::Info)
                .level_for("rustls", log::LevelFilter::Warn)
                .level_for("hyper_util", log::LevelFilter::Warn)
                .max_file_size(512 * 1024)
                .rotation_strategy(tauri_plugin_log::RotationStrategy::KeepOne)
                .build(),
        )
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_clipboard_manager::init())
        .plugin(
            tauri_plugin_window_state::Builder::new()
                .with_state_flags(StateFlags::SIZE | StateFlags::POSITION | StateFlags::MAXIMIZED)
                .with_denylist(&[chat::WINDOW])
                .build(),
        )
        .manage(chat::ChatState::default())
        .setup(|app| {
            let dir = app.path().app_data_dir()?;
            std::fs::create_dir_all(&dir)?;
            let db = db::Db::open(&dir.join("kala.db"))?;
            app.manage(Arc::new(AppState::new(db)?));

            let handle = app.handle().clone();
            build_main_window(&handle)?;
            sync::start_background_sync(&handle);

            // The page normally reveals the window once it has painted, which
            // avoids a white flash. This keeps a page that fails to load from
            // leaving an invisible process behind.
            tauri::async_runtime::spawn(async move {
                tokio::time::sleep(SHOW_ANYWAY_AFTER).await;
                if let Some(window) = handle.get_webview_window(MAIN_WINDOW) {
                    let _ = window.show();
                }
            });
            Ok(())
        })
        .invoke_handler(move |invoke| {
            // Second lock on the door after the capability files: the remote
            // chat sites must never reach an app command, whatever else changes.
            let label = invoke.message.webview_ref().label().to_string();
            if label != MAIN_WINDOW && label != chat::SHELL {
                log::warn!("refused a command from webview {label}");
                invoke.resolver.reject("Not allowed");
                return true;
            }
            commands(invoke)
        })
        .run(tauri::generate_context!())
        .expect("error while running Kala");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u(s: &str) -> url::Url {
        url::Url::parse(s).unwrap()
    }

    #[test]
    fn only_the_apps_own_origin_counts_as_the_app() {
        assert!(is_app_url(&u("tauri://localhost/index.html")));
        assert!(is_app_url(&u("http://tauri.localhost/index.html")));
        assert!(is_app_url(&u("https://tauri.localhost/")));
        assert!(!is_app_url(&u("https://example.com/")));
        assert!(!is_app_url(&u("https://tauri.localhost.evil.example/")));
        assert!(!is_app_url(&u("file:///index.html")));
    }
}
