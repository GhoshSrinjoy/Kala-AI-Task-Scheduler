fn main() {
    // Declaring the commands here is what makes Tauri check them against
    // capabilities. Without this manifest every registered command is callable
    // from every webview, including the remote chat sites.
    let manifest = tauri_build::AppManifest::new().commands(&[
        "app_ready",
        "get_state",
        "list_events",
        "search_events",
        "create_event",
        "update_event",
        "delete_event",
        "set_calendar_visible",
        "set_calendar_color",
        "sync_now",
        "get_oauth_config",
        "set_oauth_config",
        "connect_oauth",
        "cancel_oauth",
        "connect_caldav",
        "remove_account",
        "open_url",
        "chat_toggle",
        "chat_state",
        "chat_select",
        "chat_set_collapsed",
        "chat_close",
        "chat_open_external",
        "chat_share_agenda",
    ]);
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(manifest))
        .expect("failed to run tauri-build");
}
