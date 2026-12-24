import { listen } from "@tauri-apps/api/event";
import { api, errorMessage, type Account, type CalEvent, type Calendar, type EventDraft } from "./api";
import { addDays, addMonths, fmt, monthGrid, startOfDay, startOfWeek, weekDays } from "./dates";

export type View = "day" | "week" | "month" | "list";

const VIEWS: View[] = ["day", "week", "month", "list"];
const LIST_DAYS = 30;
const VIEW_KEY = "kala.view";

function savedView(): View {
  try {
    const stored = localStorage.getItem(VIEW_KEY) as View | null;
    if (stored && VIEWS.includes(stored)) return stored;
  } catch {
    // Storage can be unavailable; the default is fine.
  }
  return "week";
}

/** What the floating event card is showing. */
export type Popover =
  | { kind: "details"; event: CalEvent; anchor: DOMRect }
  | { kind: "editor"; event: CalEvent | null; draft: EventDraft; anchor: DOMRect | null };

class Store {
  view = $state<View>(savedView());
  cursor = $state(startOfDay(new Date()));
  today = $state(startOfDay(new Date()));
  accounts = $state<Account[]>([]);
  calendars = $state<Calendar[]>([]);
  events = $state<CalEvent[]>([]);
  syncing = $state(false);
  loaded = $state(false);
  popover = $state<Popover | null>(null);
  accountsOpen = $state(false);
  searchQuery = $state("");
  searchResults = $state<CalEvent[] | null>(null);
  toast = $state<string | null>(null);

  calendarById = $derived(new Map(this.calendars.map((c) => [c.id, c])));
  writableCalendars = $derived(this.calendars.filter((c) => !c.readOnly));

  defaultCalendar = $derived(
    this.writableCalendars.find((c) => c.isDefault && c.visible && c.accountId !== "local") ??
      this.writableCalendars.find((c) => c.isDefault && c.visible) ??
      this.writableCalendars[0],
  );

  range = $derived.by((): { start: Date; end: Date } => {
    switch (this.view) {
      case "day":
        return { start: this.cursor, end: addDays(this.cursor, 1) };
      case "week": {
        const start = startOfWeek(this.cursor);
        return { start, end: addDays(start, 7) };
      }
      case "month": {
        const grid = monthGrid(this.cursor);
        return { start: grid[0], end: addDays(grid[41], 1) };
      }
      case "list":
        return { start: this.cursor, end: addDays(this.cursor, LIST_DAYS) };
    }
  });

  title = $derived.by(() => {
    switch (this.view) {
      case "day":
        return fmt.longDay.format(this.cursor);
      case "week": {
        const days = weekDays(this.cursor);
        const [first, last] = [days[0], days[6]];
        if (first.getMonth() === last.getMonth()) return fmt.monthYear.format(first);
        return `${fmt.monthDay.format(first)} – ${fmt.monthDay.format(last)}, ${last.getFullYear()}`;
      }
      case "month":
        return fmt.monthYear.format(this.cursor);
      case "list":
        return fmt.monthYear.format(this.cursor);
    }
  });

  private loadToken = 0;

  async init() {
    await this.refreshState();
    await this.refreshEvents();
    this.loaded = true;
    void listen("data-changed", () => {
      void this.refreshState();
      void this.refreshEvents();
      if (this.searchResults) void this.runSearch();
    });
    void listen<boolean>("sync-state", (e) => {
      this.syncing = e.payload;
    });
    // Rolls "today" over if the app is left open past midnight.
    setInterval(() => {
      const now = startOfDay(new Date());
      if (now.getTime() !== this.today.getTime()) this.today = now;
    }, 60_000);
  }

  async refreshState() {
    try {
      const state = await api.getState();
      this.accounts = state.accounts;
      this.calendars = state.calendars;
      this.syncing = state.syncing;
    } catch (e) {
      this.showToast(errorMessage(e));
    }
  }

  async refreshEvents() {
    const token = ++this.loadToken;
    const { start, end } = this.range;
    // A day of margin either side: all-day events are stored against UTC midnights.
    const from = addDays(start, -1).getTime();
    const to = addDays(end, 1).getTime();
    try {
      const events = await api.listEvents(from, to);
      // Navigating quickly can finish requests out of order; only the latest counts.
      if (token === this.loadToken) this.events = events;
    } catch (e) {
      this.showToast(errorMessage(e));
    }
  }

  setView(view: View) {
    this.view = view;
    try {
      localStorage.setItem(VIEW_KEY, view);
    } catch {
      // Only a convenience; nothing depends on it.
    }
    void this.refreshEvents();
  }

  goTo(date: Date) {
    this.cursor = startOfDay(date);
    void this.refreshEvents();
  }

  step(direction: 1 | -1) {
    switch (this.view) {
      case "day":
        return this.goTo(addDays(this.cursor, direction));
      case "week":
        return this.goTo(addDays(this.cursor, 7 * direction));
      case "month":
        return this.goTo(addMonths(this.cursor, direction));
      case "list":
        return this.goTo(addDays(this.cursor, LIST_DAYS * direction));
    }
  }

  openDay(date: Date) {
    this.cursor = startOfDay(date);
    this.setView("day");
  }

  /** Starts a new event in the editor, on the best calendar for it. */
  newEvent(start: Date, end: Date, allDay: boolean, anchor: DOMRect | null) {
    const calendar = this.defaultCalendar;
    if (!calendar) return;
    this.popover = {
      kind: "editor",
      event: null,
      anchor,
      draft: {
        calendarId: calendar.id,
        title: "",
        allDay,
        start: allDay ? Date.UTC(start.getFullYear(), start.getMonth(), start.getDate()) : start.getTime(),
        end: allDay ? Date.UTC(end.getFullYear(), end.getMonth(), end.getDate()) : end.getTime(),
        location: "",
        notes: "",
      },
    };
  }

  newEventNow() {
    const now = new Date();
    const base = new Date(this.cursor);
    const isToday = base.getTime() === startOfDay(now).getTime();
    base.setHours(isToday ? now.getHours() + 1 : 9, 0, 0, 0);
    this.newEvent(base, new Date(base.getTime() + 3_600_000), false, null);
  }

  showDetails(event: CalEvent, anchor: DOMRect) {
    this.popover = { kind: "details", event, anchor };
  }

  edit(event: CalEvent, anchor: DOMRect | null) {
    this.popover = {
      kind: "editor",
      event,
      anchor,
      draft: {
        calendarId: event.calendarId,
        title: event.title,
        allDay: event.allDay,
        start: event.start,
        end: event.end,
        location: event.location,
        notes: event.notes,
      },
    };
  }

  /** Applied to the visible copy first, so a drag lands instantly. */
  async moveEvent(event: CalEvent, start: number, end: number) {
    const previous = this.events;
    this.events = previous.map((e) => (e.id === event.id ? { ...e, start, end } : e));
    try {
      await api.updateEvent(event.id, {
        calendarId: event.calendarId,
        title: event.title,
        allDay: event.allDay,
        start,
        end,
        location: event.location,
        notes: event.notes,
      });
    } catch (e) {
      this.events = previous;
      this.showToast(errorMessage(e));
    }
  }

  async runSearch() {
    const query = this.searchQuery.trim();
    if (!query) {
      this.searchResults = null;
      return;
    }
    try {
      const results = await api.searchEvents(query);
      if (query === this.searchQuery.trim()) this.searchResults = results;
    } catch (e) {
      this.showToast(errorMessage(e));
    }
  }

  clearSearch() {
    this.searchQuery = "";
    this.searchResults = null;
  }

  private toastTimer: ReturnType<typeof setTimeout> | undefined;

  showToast(message: string) {
    this.toast = message;
    clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => {
      this.toast = null;
    }, 5000);
  }
}

export const store = new Store();
