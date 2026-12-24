<script lang="ts">
  import type { CalEvent } from "../lib/api";
  import { addDays, eventDayRange, fmt, occursOn, sameDay } from "../lib/dates";
  import { store } from "../lib/store.svelte";

  let { search }: { search?: CalEvent[] } = $props();

  interface Group {
    day: Date;
    events: CalEvent[];
  }

  const groups = $derived.by((): Group[] => {
    if (search) {
      // Search results sit once under their first day, soonest-to-oldest as returned.
      const byDay = new Map<number, Group>();
      for (const event of search) {
        const day = eventDayRange(event).start;
        const key = day.getTime();
        if (!byDay.has(key)) byDay.set(key, { day, events: [] });
        byDay.get(key)!.events.push(event);
      }
      return [...byDay.values()];
    }
    const out: Group[] = [];
    const { start, end } = store.range;
    for (let day = start; day < end; day = addDays(day, 1)) {
      const events = store.events
        .filter((e) => occursOn(e, day))
        .sort((a, b) => Number(b.allDay) - Number(a.allDay) || a.start - b.start);
      if (events.length) out.push({ day, events });
    }
    return out;
  });

  function colorOf(event: CalEvent) {
    return store.calendarById.get(event.calendarId)?.color ?? "#8e8e93";
  }

  function timeLabel(event: CalEvent) {
    if (event.allDay) return "All day";
    return `${fmt.time.format(new Date(event.start))} – ${fmt.time.format(new Date(event.end))}`;
  }
</script>

<div class="list">
  {#if groups.length === 0}
    <div class="empty">
      {#if search}
        <p>No events match “{store.searchQuery.trim()}”.</p>
      {:else}
        <p>Nothing scheduled for the next 30 days.</p>
      {/if}
    </div>
  {:else}
    <div class="inner">
      {#each groups as group (group.day.getTime())}
        <section>
          <h2 class:today={sameDay(group.day, store.today)}>
            {search ? fmt.longDay.format(group.day) : fmt.fullDay.format(group.day)}
          </h2>
          {#each group.events as event (event.id)}
            <button
              class="item"
              class:tentative={event.tentative}
              style:--c={colorOf(event)}
              onclick={(e) => store.showDetails(event, e.currentTarget.getBoundingClientRect())}
            >
              <span class="dot"></span>
              <span class="time">{timeLabel(event)}</span>
              <span class="title">{event.title}</span>
              {#if event.location}<span class="location">{event.location}</span>{/if}
            </button>
          {/each}
        </section>
      {/each}
    </div>
  {/if}
</div>

<style>
  .list {
    position: absolute;
    inset: 0;
    overflow-y: auto;
  }

  .inner {
    max-width: 760px;
    margin: 0 auto;
    padding: 8px 20px 40px;
  }

  h2 {
    position: sticky;
    top: 0;
    margin: 0;
    padding: 14px 8px 5px;
    font-size: 13px;
    font-weight: 600;
    background: var(--bg);
    z-index: 1;
    border-bottom: 0.5px solid var(--line);
  }

  h2.today {
    color: var(--today);
  }

  .item {
    display: flex;
    align-items: center;
    gap: 10px;
    width: 100%;
    min-height: 32px;
    padding: 5px 8px;
    border-radius: 6px;
    text-align: left;
    margin-top: 2px;
  }

  .item:hover {
    background: var(--bg-hover);
  }

  .tentative {
    opacity: 0.7;
  }

  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--c);
    flex: none;
  }

  .time {
    width: 150px;
    flex: none;
    color: var(--text-2);
    font-size: 12px;
    font-variant-numeric: tabular-nums;
  }

  .title {
    font-weight: 500;
    min-width: 0;
    overflow: hidden;
    white-space: nowrap;
    text-overflow: ellipsis;
  }

  .location {
    flex: 1 1 0;
    min-width: 0;
    color: var(--text-3);
    font-size: 12px;
    overflow: hidden;
    white-space: nowrap;
    text-overflow: ellipsis;
    text-align: right;
  }

  .empty {
    height: 100%;
    display: grid;
    place-items: center;
    color: var(--text-2);
    font-size: 14px;
  }
</style>
