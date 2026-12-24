import type { CalEvent } from "./api";
import { addDays, daysBetween, eventDayRange, isSpanning, startOfDay } from "./dates";

export interface PlacedTimed {
  event: CalEvent;
  /** Minutes from this day's midnight. */
  top: number;
  height: number;
  column: number;
  columns: number;
  continuesBefore: boolean;
  continuesAfter: boolean;
}

const MIN_HEIGHT_MINUTES = 22;

/**
 * Lays one day's timed events out side by side: each overlapping cluster shares
 * the day's width, and an event goes in the first column free at its start.
 */
export function layoutDay(events: CalEvent[], day: Date): PlacedTimed[] {
  const dayStart = startOfDay(day).getTime();
  const dayEnd = addDays(startOfDay(day), 1).getTime();
  const pieces = events
    .filter((e) => !isSpanning(e) && e.start < dayEnd && Math.max(e.end, e.start + 1) > dayStart)
    .map((event) => {
      const start = Math.max(event.start, dayStart);
      const end = Math.min(Math.max(event.end, event.start), dayEnd);
      const top = (start - dayStart) / 60_000;
      return {
        event,
        top,
        height: Math.max((end - start) / 60_000, MIN_HEIGHT_MINUTES),
        column: 0,
        columns: 1,
        continuesBefore: event.start < dayStart,
        continuesAfter: event.end > dayEnd,
      };
    })
    .sort((a, b) => a.top - b.top || b.height - a.height);

  let cluster: PlacedTimed[] = [];
  let clusterEnd = -1;
  const finish = () => {
    const columns = Math.max(...cluster.map((p) => p.column)) + 1;
    for (const p of cluster) p.columns = columns;
    cluster = [];
  };
  const columnEnds: number[] = [];
  for (const piece of pieces) {
    if (cluster.length > 0 && piece.top >= clusterEnd) {
      finish();
      columnEnds.length = 0;
    }
    let column = columnEnds.findIndex((end) => end <= piece.top);
    if (column === -1) column = columnEnds.length;
    columnEnds[column] = piece.top + piece.height;
    piece.column = column;
    cluster.push(piece);
    clusterEnd = Math.max(clusterEnd, piece.top + piece.height);
  }
  if (cluster.length > 0) finish();
  return pieces;
}

export interface PlacedBar {
  event: CalEvent;
  /** Column indexes within the row, `endCol` exclusive. */
  startCol: number;
  endCol: number;
  lane: number;
  continuesBefore: boolean;
  continuesAfter: boolean;
}

/**
 * Stacks events into lanes across one row of days, longest first, so multi-day
 * bars line up and single-day items fill in around them.
 */
export function layoutRow(events: CalEvent[], rowStart: Date, dayCount: number): PlacedBar[] {
  const start = startOfDay(rowStart);
  const bars = events
    .map((event) => {
      const range = eventDayRange(event);
      const startCol = daysBetween(start, range.start);
      const endCol = daysBetween(start, range.end);
      return {
        event,
        startCol: Math.max(startCol, 0),
        endCol: Math.min(endCol, dayCount),
        lane: 0,
        continuesBefore: startCol < 0,
        continuesAfter: endCol > dayCount,
      };
    })
    .filter((b) => b.startCol < b.endCol)
    .sort((a, b) => {
      const spanA = a.endCol - a.startCol;
      const spanB = b.endCol - b.startCol;
      return (
        a.startCol - b.startCol ||
        spanB - spanA ||
        Number(b.event.allDay) - Number(a.event.allDay) ||
        a.event.start - b.event.start
      );
    });

  const laneEnds: number[] = [];
  for (const bar of bars) {
    let lane = laneEnds.findIndex((end) => end <= bar.startCol);
    if (lane === -1) lane = laneEnds.length;
    laneEnds[lane] = bar.endCol;
    bar.lane = lane;
  }
  return bars;
}
