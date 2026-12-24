import { invoke } from "@tauri-apps/api/core";

export type Provider = "local" | "google" | "microsoft" | "caldav";
export type AccountStatus = "ok" | "needs_auth" | "offline" | "error";

export interface Account {
  id: string;
  provider: Provider;
  label: string;
  serverUrl: string | null;
  status: AccountStatus;
  lastError: string | null;
  lastSync: number | null;
}

export interface Calendar {
  id: string;
  accountId: string;
  remoteId: string;
  name: string;
  color: string;
  visible: boolean;
  readOnly: boolean;
  isDefault: boolean;
}

export interface Attendee {
  name: string | null;
  email: string | null;
  status: string | null;
}

/** Timed events hold real instants. All-day events hold UTC midnights with an exclusive end. */
export interface CalEvent {
  id: string;
  calendarId: string;
  title: string;
  allDay: boolean;
  start: number;
  end: number;
  location: string;
  notes: string;
  meetingUrl: string | null;
  webUrl: string | null;
  recurring: boolean;
  attendees: Attendee[];
  organizer: string | null;
  tentative: boolean;
}

export interface EventDraft {
  calendarId: string;
  title: string;
  allDay: boolean;
  start: number;
  end: number;
  location: string;
  notes: string;
}

export interface AppSnapshot {
  accounts: Account[];
  calendars: Calendar[];
  syncing: boolean;
}

export interface OAuthConfig {
  googleClientId: string;
  googleClientSecret: string;
  microsoftClientId: string;
}

export type ChatSite = "chatgpt" | "claude";

export interface ChatSnapshot {
  site: ChatSite;
  collapsed: boolean;
}

export interface ApiError {
  kind: string;
  message: string;
}

export function errorMessage(e: unknown): string {
  if (e && typeof e === "object" && "message" in e) return String((e as ApiError).message);
  return String(e);
}

export function errorKind(e: unknown): string | undefined {
  return e && typeof e === "object" && "kind" in e ? String((e as ApiError).kind) : undefined;
}

export const api = {
  appReady: () => invoke<void>("app_ready"),
  getState: () => invoke<AppSnapshot>("get_state"),
  listEvents: (from: number, to: number) => invoke<CalEvent[]>("list_events", { from, to }),
  searchEvents: (query: string) => invoke<CalEvent[]>("search_events", { query }),
  createEvent: (draft: EventDraft) => invoke<void>("create_event", { draft }),
  updateEvent: (id: string, draft: EventDraft) => invoke<void>("update_event", { id, draft }),
  deleteEvent: (id: string) => invoke<void>("delete_event", { id }),
  setCalendarVisible: (id: string, visible: boolean) => invoke<void>("set_calendar_visible", { id, visible }),
  setCalendarColor: (id: string, color: string) => invoke<void>("set_calendar_color", { id, color }),
  syncNow: () => invoke<void>("sync_now"),
  getOAuthConfig: () => invoke<OAuthConfig>("get_oauth_config"),
  setOAuthConfig: (config: OAuthConfig) => invoke<void>("set_oauth_config", { config }),
  connectOAuth: (provider: "google" | "microsoft") => invoke<string>("connect_oauth", { provider }),
  cancelOAuth: () => invoke<void>("cancel_oauth"),
  connectCalDav: (credentials: { server: string; username: string; password: string }) =>
    invoke<string>("connect_caldav", { credentials }),
  removeAccount: (id: string) => invoke<void>("remove_account", { id }),
  openUrl: (url: string) => invoke<void>("open_url", { url }),
  chatToggle: () => invoke<void>("chat_toggle"),
  chatState: () => invoke<ChatSnapshot>("chat_state"),
  chatSelect: (site: ChatSite) => invoke<ChatSnapshot>("chat_select", { site }),
  chatSetCollapsed: (collapsed: boolean) => invoke<ChatSnapshot>("chat_set_collapsed", { collapsed }),
  chatClose: () => invoke<void>("chat_close"),
  chatOpenExternal: () => invoke<void>("chat_open_external"),
  chatShareAgenda: () => invoke<void>("chat_share_agenda"),
};
