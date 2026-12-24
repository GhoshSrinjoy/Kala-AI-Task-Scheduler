<script lang="ts">
  import type { CalEvent } from "../lib/api";
  import { addDays, fmt, monthGrid, sameDay, startOfDay } from "../lib/dates";
  import { layoutRow, type PlacedBar } from "../lib/layout";
  import { store } from "../lib/store.svelte";

  const LANE_HEIGHT = 19;
  const DAY_LABEL_HEIGHT = 25;

  const grid = $derived(monthGrid(store.cursor));
  const weeks = $derived(Array.from({ length: 6 }, (_, i) => grid.slice(i * 7, i * 7 + 7)));
  const headers = $derived(grid.slice(0, 7).map((d) => fmt.weekdayShort.format(d)));

  let rowsHeight = $state(0);
  const rowHeight = $derived(rowsHeight / 6);
  // One lane is held back for the "+N more" line.
  const visibleLanes = $derived(Math.max(1, Math.floor((rowHeight - DAY_LABEL_HEIGHT - 3) / LANE_HEIGHT) - 1));

  const rows = $derived(
    weeks.map((week) => {
      const bars = layoutRow(store.events, week[0], 7);
      const hiddenPerDay = week.map((_, col) =>
        bars.filter((b) => b.lane >= visibleLanes && b.startCol <= col && col < b.endCol).length,
      );
      return { week, bars: bars.filter((b) => b.lane < visibleLanes), hiddenPerDay };
    }),
  );

  function colorOf(event: CalEvent) {
    return store.calendarById.get(event.calendarId)?.color ?? "#8e8e93";
  }

  function isBar(bar: PlacedBar) {
    return bar.event.allDay || bar.endCol - bar.startCol > 1 || bar.continuesBefore || bar.continuesAfter;
  }

  function newOn(day: Date, e: MouseEvent) {
    const start = new Date(day);
    start.setHours(9, 0, 0, 0);
    store.newEvent(start, new Date(start.getTime() + 3_600_000), false, (e.currentTarget as HTMLElement).getBoundingClientRect());
  }
</script>

<div class="month">
  <div class="headers">
    {#each headers as header}
      <div class="header">{header}</div>
    {/each}
  </div>
  <div class="rows" bind:clientHeight={rowsHeight}>
    {#each rows as { week, bars, hiddenPerDay } (week[0].getTime())}
      <div class="row">
        {#each week as day, col (day.getTime())}
          <!-- svelte-ignore a11y_no_static_element_interactions -->
          <div
            class="cell"
            class:outside={day.getMonth() !== store.cursor.getMonth()}
            class:weekend={day.getDay() === 0 || day.getDay() === 6}
            ondblclick={(e) => newOn(day, e)}
          >
            <button
              class="day"
              class:today={sameDay(day, store.today)}
              aria-label={fmt.longDay.format(day)}
              onclick={() => store.openDay(startOfDay(day))}
            >
              {day.getDate() === 1 ? fmt.monthDay.format(day) : day.getDate()}
            </button>
            {#if hiddenPerDay[col] > 0}
              <button
                class="more"
                style:top="{DAY_LABEL_HEIGHT + visibleLanes * LANE_HEIGHT}px"
                onclick={() => store.openDay(day)}
              >
                {hiddenPerDay[col]} more
              </button>
            {/if}
          </div>
        {/each}
        {#each bars as bar (bar.event.id)}
          <button
            class="chip event-tint"
            class:bar={isBar(bar)}
            class:before={bar.continuesBefore}
            class:after={bar.continuesAfter}
            class:tentative={bar.event.tentative}
            style:--c={colorOf(bar.event)}
            style:left="calc({(bar.startCol / 7) * 100}% + 2px)"
            style:width="calc({((bar.endCol - bar.startCol) / 7) * 100}% - 4px)"
            style:top="{DAY_LABEL_HEIGHT + bar.lane * LANE_HEIGHT}px"
            ondblclick={(e) => e.stopPropagation()}
            onclick={(e) => store.showDetails(bar.event, e.currentTarget.getBoundingClientRect())}
          >
            {#if !isBar(bar)}<span class="dot"></span>{/if}
            <span class="chip-title">{bar.event.title}</span>
            {#if !isBar(bar)}<span class="chip-time">{fmt.time.format(new Date(bar.event.start))}</span>{/if}
          </button>
        {/each}
      </div>
    {/each}
  </div>
</div>

<style>
  .month {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
  }

  .headers {
    display: grid;
    grid-template-columns: repeat(7, minmax(0, 1fr));
    flex: none;
    height: 26px;
    border-bottom: 0.5px solid var(--line-strong);
  }

  .header {
    text-align: right;
    padding: 5px 9px 0 0;
    font-size: 12px;
    color: var(--text-2);
  }

  .rows {
    flex: 1;
    min-height: 0;
    display: grid;
    grid-template-rows: repeat(6, minmax(0, 1fr));
  }

  .row {
    position: relative;
    display: grid;
    grid-template-columns: repeat(7, minmax(0, 1fr));
    border-bottom: 0.5px solid var(--line);
    overflow: hidden;
    min-height: 0;
  }

  .cell {
    position: relative;
    border-left: 0.5px solid var(--line);
    min-width: 0;
  }

  .cell:first-child {
    border-left: 0;
  }

  .weekend {
    background: color-mix(in srgb, var(--text) 1.8%, transparent);
  }

  .day {
    position: absolute;
    right: 4px;
    top: 2px;
    min-width: 21px;
    height: 21px;
    padding: 0 5px;
    border-radius: 11px;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }

  .day:hover {
    background: var(--bg-hover);
  }

  .outside .day {
    color: var(--text-3);
  }

  .today,
  .today:hover {
    background: var(--today);
    color: #fff;
    font-weight: 600;
  }

  .more {
    position: absolute;
    left: 6px;
    height: 17px;
    font-size: 11px;
    color: var(--text-2);
    font-weight: 500;
  }

  .more:hover {
    color: var(--text);
  }

  .chip {
    position: absolute;
    display: flex;
    align-items: center;
    gap: 5px;
    height: 17px;
    padding: 0 5px;
    border-radius: 4px;
    font-size: 11.5px;
    text-align: left;
    min-width: 0;
    z-index: 1;
  }

  .chip:hover {
    background: var(--bg-hover);
  }

  .bar {
    background: var(--tint);
    color: var(--tint-text);
    font-weight: 500;
  }

  .bar:hover {
    background: var(--tint-strong);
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
    opacity: 0.72;
  }

  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--c);
    flex: none;
  }

  .chip-title {
    flex: 1;
    min-width: 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .chip-time {
    flex: none;
    font-size: 10.5px;
    color: var(--text-3);
    font-variant-numeric: tabular-nums;
  }

  @media (max-width: 1060px) {
    .chip-time {
      display: none;
    }
  }
</style>
