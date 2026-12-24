<script lang="ts">
  import { addMonths, fmt, monthGrid, sameDay, weekDays } from "../lib/dates";
  import { store } from "../lib/store.svelte";
  import Icon from "./Icon.svelte";

  // Browsing here doesn't move the main view until a day is picked.
  let shown = $state(new Date(store.cursor));

  $effect(() => {
    shown = new Date(store.cursor);
  });

  const grid = $derived(monthGrid(shown));
  const headers = weekDays(new Date()).map((d) => fmt.weekdayNarrow.format(d));
</script>

<section>
  <div class="head">
    <span class="title">{fmt.monthYear.format(shown)}</span>
    <button class="icon-button small" aria-label="Previous month" onclick={() => (shown = addMonths(shown, -1))}>
      <Icon name="chevronLeft" size={11} />
    </button>
    <button class="icon-button small" aria-label="Next month" onclick={() => (shown = addMonths(shown, 1))}>
      <Icon name="chevronRight" size={11} />
    </button>
  </div>
  <div class="grid">
    {#each headers as header}
      <span class="weekday">{header}</span>
    {/each}
    {#each grid as day (day.getTime())}
      <button
        class="day"
        class:outside={day.getMonth() !== shown.getMonth()}
        class:today={sameDay(day, store.today)}
        class:selected={sameDay(day, store.cursor)}
        aria-label={fmt.longDay.format(day)}
        onclick={() => store.goTo(day)}
      >
        {day.getDate()}
      </button>
    {/each}
  </div>
</section>

<style>
  section {
    padding: 0 12px;
  }

  .head {
    display: flex;
    align-items: center;
    height: 26px;
    margin-bottom: 2px;
    padding-left: 4px;
  }

  .title {
    flex: 1;
    font-weight: 600;
    font-size: 12px;
  }

  .small {
    width: 20px;
    height: 20px;
  }

  .grid {
    display: grid;
    grid-template-columns: repeat(7, 1fr);
    justify-items: center;
    row-gap: 1px;
  }

  .weekday {
    font-size: 10px;
    font-weight: 500;
    color: var(--text-3);
    height: 18px;
    line-height: 18px;
  }

  .day {
    width: 23px;
    height: 23px;
    border-radius: 50%;
    font-size: 11px;
    font-variant-numeric: tabular-nums;
  }

  .day:hover {
    background: var(--bg-hover);
  }

  .outside {
    color: var(--text-3);
  }

  .selected {
    background: var(--bg-active);
    font-weight: 600;
  }

  .today {
    color: var(--today);
    font-weight: 600;
  }

  .today.selected,
  .today.selected:hover {
    background: var(--today);
    color: #fff;
  }
</style>
