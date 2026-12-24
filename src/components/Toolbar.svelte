<script lang="ts">
  import { api } from "../lib/api";
  import { store, type View } from "../lib/store.svelte";
  import Icon from "./Icon.svelte";

  const VIEWS: { id: View; label: string }[] = [
    { id: "day", label: "Day" },
    { id: "week", label: "Week" },
    { id: "month", label: "Month" },
    { id: "list", label: "List" },
  ];

  let searchTimer: ReturnType<typeof setTimeout> | undefined;

  function onSearchInput() {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => void store.runSearch(), 120);
  }
</script>

<header data-tauri-drag-region>
  <h1 data-tauri-drag-region>
    {#if store.searchResults}Search results{:else}{store.title}{/if}
  </h1>

  <div class="search">
    <span class="glass"><Icon name="search" size={13} /></span>
    <input
      id="search-field"
      type="search"
      placeholder="Search"
      aria-label="Search events"
      autocomplete="off"
      spellcheck="false"
      bind:value={store.searchQuery}
      oninput={onSearchInput}
      onkeydown={(e) => {
        if (e.key === "Escape") {
          e.stopPropagation();
          store.clearSearch();
          e.currentTarget.blur();
        }
      }}
    />
  </div>

  <div class="nav">
    <button class="icon-button" aria-label="Previous" onclick={() => store.step(-1)}>
      <Icon name="chevronLeft" size={14} />
    </button>
    <button class="push-button today" onclick={() => store.goTo(new Date())}>Today</button>
    <button class="icon-button" aria-label="Next" onclick={() => store.step(1)}>
      <Icon name="chevronRight" size={14} />
    </button>
  </div>

  <div class="segmented" role="tablist" aria-label="Calendar view">
    {#each VIEWS as view}
      <button
        role="tab"
        aria-selected={store.view === view.id}
        class:on={store.view === view.id}
        onclick={() => {
          store.clearSearch();
          store.setView(view.id);
        }}
      >
        {view.label}
      </button>
    {/each}
  </div>

  <button
    class="icon-button"
    title="New event (N)"
    aria-label="New event"
    disabled={!store.defaultCalendar}
    onclick={() => store.newEventNow()}
  >
    <Icon name="plus" size={16} />
  </button>
  <button class="icon-button" title="Chat (Ctrl+J)" aria-label="Open chat" onclick={() => api.chatToggle()}>
    <Icon name="chat" size={16} />
  </button>
</header>

<style>
  header {
    display: flex;
    align-items: center;
    gap: 10px;
    height: 52px;
    padding: 0 12px 0 18px;
    flex: none;
    border-bottom: 0.5px solid var(--line);
  }

  h1 {
    flex: 1;
    min-width: 0;
    margin: 0;
    font-size: 17px;
    font-weight: 600;
    letter-spacing: -0.01em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .search {
    position: relative;
    width: 160px;
    flex-shrink: 1;
  }

  .glass {
    position: absolute;
    left: 8px;
    top: 50%;
    transform: translateY(-50%);
    display: flex;
    color: var(--text-3);
    pointer-events: none;
  }

  input {
    width: 100%;
    height: 26px;
    padding-left: 26px;
  }

  input::-webkit-search-cancel-button {
    display: none;
  }

  .nav {
    display: flex;
    align-items: center;
    gap: 2px;
  }

  .today {
    height: 24px;
    padding: 0 10px;
  }

  @media (max-width: 960px) {
    .search {
      width: 110px;
    }
  }
</style>
