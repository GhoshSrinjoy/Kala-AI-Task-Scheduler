import type { CalEvent } from "./api";

export const MINUTE = 60_000;
export const HOUR = 60 * MINUTE;
export const DAY = 24 * HOUR;

export function startOfDay(d: Date): Date {
  return new Date(d.getFullYear(), d.getMonth(), d.getDate());
}

export function addDays(d: Date, n: number): Date {
  // Calendar arithmetic rather than adding milliseconds, so DST days stay whole.
  return new Date(d.getFullYear(), d.getMonth(), d.getDate() + n, d.getHours(), d.getMinutes());
}

export function addMonths(d: Date, n: number): Date {
  const target = new Date(d.getFullYear(), d.getMonth() + n, 1);
  const lastDay = new Date(target.getFullYear(), target.getMonth() + 1, 0).getDate();
  target.setDate(Math.min(d.getDate(), lastDay));
  return target;
}

export function sameDay(a: Date, b: Date): boolean {
  return a.getFullYear() === b.getFullYear() && a.getMonth() === b.getMonth() && a.getDate() === b.getDate();
}

/** Whole days between two local dates, unaffected by DST. */
export function daysBetween(a: Date, b: Date): number {
  const utcA = Date.UTC(a.getFullYear(), a.getMonth(), a.getDate());
  const utcB = Date.UTC(b.getFullYear(), b.getMonth(), b.getDate());
  return Math.round((utcB - utcA) / DAY);
}

export function firstDayOfWeek(): number {
  try {
    const locale = new Intl.Locale(navigator.language) as Intl.Locale & {
      getWeekInfo?: () => { firstDay: number };
      weekInfo?: { firstDay: number };
    };
    const day = locale.getWeekInfo?.().firstDay ?? locale.weekInfo?.firstDay;
    if (day) return day % 7;
  } catch {
    // Fall through to the default.
  }
  return 1;
}

export function startOfWeek(d: Date, first = firstDayOfWeek()): Date {
  const day = startOfDay(d);
  return addDays(day, -((day.getDay() - first + 7) % 7));
}

export function weekDays(d: Date): Date[] {
  const start = startOfWeek(d);
  return Array.from({ length: 7 }, (_, i) => addDays(start, i));
}

/** The six-week grid a month view shows. */
export function monthGrid(d: Date): Date[] {
  const start = startOfWeek(new Date(d.getFullYear(), d.getMonth(), 1));
  return Array.from({ length: 42 }, (_, i) => addDays(start, i));
}

/** Local dates an event occupies: `start` inclusive, `end` exclusive, both at local midnight. */
export function eventDayRange(ev: CalEvent): { start: Date; end: Date } {
  if (ev.allDay) {
    const s = new Date(ev.start);
    const e = new Date(ev.end);
    return {
      start: new Date(s.getUTCFullYear(), s.getUTCMonth(), s.getUTCDate()),
      end: new Date(e.getUTCFullYear(), e.getUTCMonth(), e.getUTCDate()),
    };
  }
  const start = startOfDay(new Date(ev.start));
  // An event ending exactly at midnight doesn't occupy the next day.
  const lastInstant = new Date(Math.max(ev.end - 1, ev.start));
  return { start, end: addDays(startOfDay(lastInstant), 1) };
}

export function occursOn(ev: CalEvent, day: Date): boolean {
  const { start, end } = eventDayRange(ev);
  const d = startOfDay(day);
  return d >= start && d < end;
}

/** Whether an event belongs in the all-day strip rather than the hour grid. */
export function isSpanning(ev: CalEvent): boolean {
  return ev.allDay || ev.end - ev.start >= DAY;
}

export const fmt = {
  time: new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }),
  hour: new Intl.DateTimeFormat(undefined, { hour: "numeric" }),
  weekdayShort: new Intl.DateTimeFormat(undefined, { weekday: "short" }),
  weekdayNarrow: new Intl.DateTimeFormat(undefined, { weekday: "narrow" }),
  monthYear: new Intl.DateTimeFormat(undefined, { month: "long", year: "numeric" }),
  monthDayYear: new Intl.DateTimeFormat(undefined, { month: "long", day: "numeric", year: "numeric" }),
  monthDay: new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" }),
  fullDay: new Intl.DateTimeFormat(undefined, { weekday: "long", month: "long", day: "numeric" }),
  longDay: new Intl.DateTimeFormat(undefined, { weekday: "long", month: "long", day: "numeric", year: "numeric" }),
};

export function describeWhen(ev: CalEvent): string {
  if (ev.allDay) {
    const { start, end } = eventDayRange(ev);
    const last = addDays(end, -1);
    if (sameDay(start, last)) return fmt.longDay.format(start);
    return `${fmt.fullDay.format(start)} – ${fmt.longDay.format(last)}`;
  }
  const s = new Date(ev.start);
  const e = new Date(ev.end);
  if (sameDay(s, e)) return `${fmt.longDay.format(s)}\n${fmt.time.format(s)} – ${fmt.time.format(e)}`;
  return `${fmt.fullDay.format(s)}, ${fmt.time.format(s)} –\n${fmt.fullDay.format(e)}, ${fmt.time.format(e)}`;
}

export function toDateInput(d: Date): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

export function toTimeInput(d: Date): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

export function fromInputs(date: string, time: string): Date | null {
  const [y, m, d] = date.split("-").map(Number);
  const [hh, mm] = time.split(":").map(Number);
  if (!y || !m || !d || hh === undefined || mm === undefined || Number.isNaN(hh) || Number.isNaN(mm)) return null;
  return new Date(y, m - 1, d, hh, mm);
}

export function dateInputToUtc(date: string, addDaysCount = 0): number | null {
  const [y, m, d] = date.split("-").map(Number);
  if (!y || !m || !d) return null;
  return Date.UTC(y, m - 1, d + addDaysCount);
}

export function relativeTime(ms: number, now = Date.now()): string {
  const diff = Math.max(0, now - ms);
  if (diff < MINUTE) return "just now";
  if (diff < HOUR) return `${Math.floor(diff / MINUTE)} min ago`;
  if (diff < DAY) return `${Math.floor(diff / HOUR)} hr ago`;
  return fmt.monthDay.format(new Date(ms));
}
