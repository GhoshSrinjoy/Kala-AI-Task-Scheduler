<script lang="ts">
  import { onMount } from "svelte";
  import type { CalEvent } from "../lib/api";
  import { addDays, DAY, fmt, isSpanning, MINUTE, sameDay, startOfDay, weekDays } from "../lib/dates";
  import { layoutDay, layoutRow, type PlacedTimed } from "../lib/layout";
  import { store } from "../lib/store.svelte";

  const HOUR_HEIGHT = 50;
  const PX_PER_MINUTE = HOUR_HEIGHT / 60;
  const SNAP_MINUTES = 15;
  const DRAG_THRESHOLD = 4;
  const STRIP_LANE = 22;
  const STRIP_MAX_LANES = 4;

  const days = $derived(store.view === "day" ? [store.cursor] : weekDays(store.cursor));
  const hours = Array.from({ length: 24 }, (_, i) => i);

  type Drag =
    | { kind: "create"; col: number; anchor: number; from: number; to: number }
    | { kind: "move"; event: CalEvent; start: number; end: number }
    | { kind: "resize"; event: CalEvent; end: number };

  let drag = $state<Drag | null>(null);
  let scroller: HTMLDivElement | undefined = $state();
  let columns: HTMLDivElement | undefined = $state();
  let now = $state(new Date());

  // While dragging, the moving event is drawn at its new time through normal layout.
  const shownEvents = $derived.by(() => {
    if (!drag || drag.kind === "create") return store.events;
    const active = drag;
    return store.events.map((e) => {
      if (e.id !== active.event.id) return e;
      return active.kind === "move" ? { ...e, start: active.start, end: active.end } : { ...e, end: active.end };
    });
  });

  const placedByDay = $derived(days.map((d) => layoutDay(shownEvents, d)));
  const stripBars = $derived(layoutRow(shownEvents.filter(isSpanning), days[0], days.length));
  const stripLanes = $derived(stripBars.reduce((n, b) => Math.max(n, b.lane + 1), 0));
  const stripHeight = $derived(Math.min(stripLanes, STRIP_MAX_LANES) * STRIP_LANE + 6);
  const nowColumn = $derived(days.findIndex((d) => sameDay(d, now)));
  const nowTop = $derived((now.getHours() * 60 + now.getMinutes()) * PX_PER_MINUTE);

  onMount(() => {
    const timer = setInterval(() => (now = new Date()), 30_000);
    if (scroller) {
      const focusHour = nowColumn >= 0 ? Math.max(now.getHours() - 1, 0) : 7;
      scroller.scrollTop = focusHour * HOUR_HEIGHT;
    }
    return () => clearInterval(timer);
  });

  function canEdit(event: CalEvent) {
    return !store.calendarById.get(event.calendarId)?.readOnly;
  }

  function colorOf(event: CalEvent) {
    return store.calendarById.get(event.calendarId)?.color ?? "#8e8e93";
  }

  function minuteAt(clientY: number): number {
    const rect = columns!.getBoundingClientRect();
    return Math.max(0, Math.min(24 * 60, (clientY - rect.top) / PX_PER_MINUTE));
  }

  function snap(minutes: number) {
    return Math.round(minutes / SNAP_MINUTES) * SNAP_MINUTES;
  }

  function columnAt(clientX: number): number {
    const rect = columns!.getBoundingClientRect();
    const col = Math.floor(((clientX - rect.left) / rect.width) * days.length);
    return Math.max(0, Math.min(days.length - 1, col));
  }

  function at(col: number, minutes: number): Date {
    const d = days[col];
    // Built from wall-clock parts so 9:00 stays 9:00 on a DST change day.
    return new Date(d.getFullYear(), d.getMonth(), d.getDate(), 0, minutes);
  }

  function startCreate(e: PointerEvent, col: number) {
    if (e.button !== 0 || !store.defaultCalendar) return;
    const anchor = snap(minuteAt(e.clientY) - SNAP_MINUTES / 2);
    drag = { kind: "create", col, anchor, from: anchor, to: anchor };
    trackPointer(e, (ev) => {
      if (drag?.kind !== "create") return;
      const m = snap(minuteAt(ev.clientY));
      drag = { ...drag, from: Math.min(anchor, m), to: Math.max(anchor, m) };
    }, () => {
      if (drag?.kind !== "create") return;
      const { col: c, from, to } = drag;
      const finalTo = to - from < SNAP_MINUTES ? Math.min(from + 60, 24 * 60) : to;
      const rect = (document.querySelector(".selection") as HTMLElement | null)?.getBoundingClientRect() ?? null;
      drag = null;
      store.newEvent(at(c, from), at(c, finalTo), false, rect);
    });
  }

  function startEventDrag(e: PointerEvent, placed: PlacedTimed, mode: "move" | "resize") {
    if (e.button !== 0) return;
    e.stopPropagation();
    const event = placed.event;
    const target = e.currentTarget as HTMLElement;
    const startX = e.clientX;
    const startY = e.clientY;
    const grabbedMinute = minuteAt(e.clientY);
    const grabbedCol = columnAt(e.clientX);
    const editable = canEdit(event);
    let dragging = false;

    trackPointer(e, (ev) => {
      if (!editable) return;
      if (!dragging && Math.hypot(ev.clientX - startX, ev.clientY - startY) < DRAG_THRESHOLD) return;
      dragging = true;
      const deltaMinutes = snap(minuteAt(ev.clientY) - grabbedMinute);
      if (mode === "resize") {
        const end = Math.max(event.end + deltaMinutes * MINUTE, event.start + SNAP_MINUTES * MINUTE);
        drag = { kind: "resize", event, end };
      } else {
        const deltaDays = columnAt(ev.clientX) - grabbedCol;
        const shift = deltaMinutes * MINUTE + deltaDays * DAY;
        drag = { kind: "move", event, start: event.start + shift, end: event.end + shift };
      }
    }, () => {
      const finished = drag;
      drag = null;
      if (!dragging) {
        store.showDetails(event, target.getBoundingClientRect());
        return;
      }
      if (finished?.kind === "move" && finished.start !== event.start) {
        void store.moveEvent(event, finished.start, finished.end);
      } else if (finished?.kind === "resize" && finished.end !== event.end) {
        void store.moveEvent(event, event.start, finished.end);
      }
    });
  }

  function trackPointer(down: PointerEvent, move: (e: PointerEvent) => void, up: () => void) {
    down.preventDefault();
    const onMove = (e: PointerEvent) => move(e);
    const finish = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onCancel);
    };
    const onUp = () => {
      finish();
      up();
    };
    const onCancel = () => {
      finish();
      drag = null;
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onCancel);
  }

  function timeLabel(event: CalEvent) {
    return fmt.time.format(new Date(event.start));
  }

  function newAllDay(col: number, e: MouseEvent) {
    const d = startOfDay(days[col]);
    store.newEvent(d, addDays(d, 1), true, (e.currentTarget as HTMLElement).getBoundingClientRect());
  }
</script>

<div class="grid" style:--days={days.length}>
  <div class="head">
    <div class="gutter"></div>
    <div class="head-days">
      {#each days as day, i (day.getTime())}
        <button class="head-day" class:today={sameDay(day, store.today)} onclick={() => store.openDay(day)} data-col={i}>
          <span class="dow">{fmt.weekdayShort.format(day)}</span>
          <span class="num">{day.getDate()}</span>
        </button>
      {/each}
    </div>
  </div>

  <div class="strip" style:height="{stripHeight}px">
    <div class="gutter strip-label">all-day</div>
    <div class="strip-days">
      {#each days as _, i}
        <button class="strip-cell" aria-label="New all-day event" ondblclick={(e) => newAllDay(i, e)}></button>
      {/each}
      {#each stripBars.filter((b) => b.lane < STRIP_MAX_LANES) as bar (bar.event.id)}
        <button
          class="bar event-tint"
          class:before={bar.continuesBefore}
          class:after={bar.continuesAfter}
          class:tentative={bar.event.tentative}
          style:--c={colorOf(bar.event)}
          style:left="{(bar.startCol / days.length) * 100}%"
          style:width="{((bar.endCol - bar.startCol) / days.length) * 100}%"
          style:top="{bar.lane * STRIP_LANE + 3}px"
          onclick={(e) => store.showDetails(bar.event, e.currentTarget.getBoundingClientRect())}
        >
          <span>{bar.event.title}</span>
        </button>
      {/each}
    </div>
  </div>

  <div class="scroller" bind:this={scroller}>
    <div class="body" style:height="{24 * HOUR_HEIGHT}px">
      <div class="gutter hours">
        {#each hours as hour}
          {#if hour > 0}
            <span class="hour" style:top="{hour * HOUR_HEIGHT}px">{fmt.hour.format(new Date(2000, 0, 1, hour))}</span>
          {/if}
        {/each}
      </div>
      <div class="columns" bind:this={columns}>
        {#each hours as hour}
          <div class="line" style:top="{hour * HOUR_HEIGHT}px"></div>
        {/each}
        {#each days as day, col (day.getTime())}
          <!-- svelte-ignore a11y_no_static_element_interactions -->
          <div
            class="column"
            class:weekend={day.getDay() === 0 || day.getDay() === 6}
            onpointerdown={(e) => startCreate(e, col)}
          >
            {#each placedByDay[col] as placed (placed.event.id)}
              <div
                class="event event-tint"
                class:short={placed.height < 40}
                class:tentative={placed.event.tentative}
                class:active={drag && drag.kind !== "create" && drag.event.id === placed.event.id}
                class:cut-top={placed.continuesBefore}
                class:cut-bottom={placed.continuesAfter}
                role="button"
                tabindex="0"
                aria-label="{placed.event.title}, {timeLabel(placed.event)}"
                style:--c={colorOf(placed.event)}
                style:top="{placed.top * PX_PER_MINUTE}px"
                style:height="{placed.height * PX_PER_MINUTE - 1}px"
                style:left="calc({(placed.column / placed.columns) * 100}% + 1px)"
                style:width="calc({100 / placed.columns}% - 3px)"
                onpointerdown={(e) => startEventDrag(e, placed, "move")}
                onkeydown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    store.showDetails(placed.event, e.currentTarget.getBoundingClientRect());
                  }
                }}
              >
                <div class="event-title">{placed.event.title}</div>
                {#if placed.height >= 40}
                  <div class="event-time">{timeLabel(placed.event)}</div>
                {/if}
                {#if canEdit(placed.event) && !placed.continuesAfter}
                  <!-- svelte-ignore a11y_no_static_element_interactions -->
                  <div class="resize" onpointerdown={(e) => startEventDrag(e, placed, "resize")}></div>
                {/if}
              </div>
            {/each}
            {#if drag?.kind === "create" && drag.col === col}
              <div
                class="selection"
                style:top="{drag.from * PX_PER_MINUTE}px"
                style:height="{Math.max(drag.to - drag.from, SNAP_MINUTES) * PX_PER_MINUTE}px"
              ></div>
            {/if}
          </div>
        {/each}
        {#if nowColumn >= 0}
          <div class="now" style:top="{nowTop}px" style:left="{(nowColumn / days.length) * 100}%" style:width="{100 / days.length}%">
            <span class="now-dot"></span>
          </div>
        {/if}
      </div>
    </div>
  </div>
</div>

<style>
  .grid {
    --gutter: 56px;
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
  }

  .gutter {
    width: var(--gutter);
    flex: none;
  }

  .head,
  .strip {
    display: flex;
    flex: none;
    /* Keeps columns aligned with the scrolling area below its scrollbar. */
    padding-right: 10px;
  }

  .head-days {
    flex: 1;
    display: grid;
    grid-template-columns: repeat(var(--days), minmax(0, 1fr));
    min-width: 0;
  }

  .head-day {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
    height: 34px;
    color: var(--text-2);
    border-left: 0.5px solid transparent;
    min-width: 0;
  }

  .head-day:hover .num {
    background: var(--bg-hover);
  }

  .dow {
    font-size: 12px;
    white-space: nowrap;
  }

  .num {
    display: inline-grid;
    place-items: center;
    min-width: 24px;
    height: 24px;
    padding: 0 3px;
    border-radius: 50%;
    font-size: 15px;
    font-weight: 500;
    color: var(--text);
    font-variant-numeric: tabular-nums;
  }

  .today .dow {
    color: var(--today);
  }

  .today .num,
  .today:hover .num {
    background: var(--today);
    color: #fff;
  }

  .strip {
    border-top: 0.5px solid var(--line);
    border-bottom: 0.5px solid var(--line-strong);
    min-height: 26px;
  }

  .strip-label {
    font-size: 10px;
    color: var(--text-3);
    text-align: right;
    padding: 5px 7px 0 0;
  }

  .strip-days {
    flex: 1;
    min-width: 0;
    position: relative;
    display: grid;
    grid-template-columns: repeat(var(--days), minmax(0, 1fr));
  }

  .strip-cell {
    border-left: 0.5px solid var(--line);
  }

  .bar {
    position: absolute;
    height: 20px;
    padding: 0 6px;
    border-radius: 4px;
    background: var(--tint);
    color: var(--tint-text);
    font-size: 11.5px;
    font-weight: 500;
    text-align: left;
    overflow: hidden;
    border: 1px solid transparent;
    background-clip: padding-box;
  }

  .bar span {
    display: block;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .bar:hover {
    background: var(--tint-strong);
    background-clip: padding-box;
  }

  .bar.before {
    border-top-left-radius: 0;
    border-bottom-left-radius: 0;
  }

  .bar.after {
    border-top-right-radius: 0;
    border-bottom-right-radius: 0;
  }

  .tentative {
    background-image: repeating-linear-gradient(
      135deg,
      transparent 0 5px,
      color-mix(in srgb, var(--c) 12%, transparent) 5px 10px
    );
  }

  .scroller {
    flex: 1;
    min-height: 0;
    overflow-y: scroll;
    overflow-x: hidden;
  }

  .body {
    display: flex;
    position: relative;
  }

  .hours {
    position: relative;
  }

  .hour {
    position: absolute;
    right: 7px;
    transform: translateY(-50%);
    font-size: 10.5px;
    color: var(--text-3);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }

  .columns {
    flex: 1;
    min-width: 0;
    position: relative;
    display: grid;
    grid-template-columns: repeat(var(--days), minmax(0, 1fr));
  }

  .line {
    position: absolute;
    left: 0;
    right: 0;
    height: 0.5px;
    background: var(--line);
    pointer-events: none;
  }

  .column {
    position: relative;
    border-left: 0.5px solid var(--line);
    touch-action: none;
  }

  .weekend {
    background: color-mix(in srgb, var(--text) 1.8%, transparent);
  }

  .event {
    position: absolute;
    padding: 2px 5px 2px 7px;
    border-radius: 5px;
    background: var(--tint);
    color: var(--tint-text);
    overflow: hidden;
    box-shadow: inset 2.5px 0 0 var(--c);
    font-size: 11.5px;
    line-height: 1.25;
    touch-action: none;
  }

  .event:hover {
    background: var(--tint-strong);
  }

  .event.active {
    z-index: 5;
    background: color-mix(in srgb, var(--c) 40%, var(--bg));
    box-shadow: inset 2.5px 0 0 var(--c), 0 4px 14px rgba(0, 0, 0, 0.22);
  }

  .event.cut-top {
    border-top-left-radius: 0;
    border-top-right-radius: 0;
  }

  .event.cut-bottom {
    border-bottom-left-radius: 0;
    border-bottom-right-radius: 0;
  }

  .event-title {
    font-weight: 600;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .short .event-title {
    white-space: nowrap;
  }

  .event-time {
    opacity: 0.8;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }

  .resize {
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 6px;
    cursor: ns-resize;
  }

  .selection {
    position: absolute;
    left: 1px;
    right: 3px;
    border-radius: 5px;
    background: color-mix(in srgb, var(--accent) 22%, transparent);
    box-shadow: inset 2.5px 0 0 var(--accent);
    pointer-events: none;
  }

  .now {
    position: absolute;
    height: 1.5px;
    background: var(--today);
    pointer-events: none;
    z-index: 4;
  }

  .now-dot {
    position: absolute;
    left: -4px;
    top: -3px;
    width: 7.5px;
    height: 7.5px;
    border-radius: 50%;
    background: var(--today);
  }
</style>
