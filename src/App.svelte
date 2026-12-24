<script lang="ts">
  import { onMount } from "svelte";
  import { api } from "./lib/api";
  import { store } from "./lib/store.svelte";
  import AccountsSheet from "./components/AccountsSheet.svelte";
  import EventPopover from "./components/EventPopover.svelte";
  import ListView from "./components/ListView.svelte";
  import MonthView from "./components/MonthView.svelte";
  import Sidebar from "./components/Sidebar.svelte";
  import TimeGrid from "./components/TimeGrid.svelte";
  import Toolbar from "./components/Toolbar.svelte";

  onMount(() => {
    void store.init().finally(() => api.appReady());
  });

  function isTyping(target: EventTarget | null) {
    const el = target as HTMLElement | null;
    return !!el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable);
  }

  function onKeydown(e: KeyboardEvent) {
    if (e.key === "Escape") {
      if (store.popover) store.popover = null;
      else if (store.accountsOpen) store.accountsOpen = false;
      else if (store.searchResults) store.clearSearch();
      return;
    }
    const mod = e.metaKey || e.ctrlKey;
    if (mod && e.key.toLowerCase() === "f") {
      e.preventDefault();
      document.getElementById("search-field")?.focus();
      return;
    }
    if (mod && e.key.toLowerCase() === "j") {
      e.preventDefault();
      void api.chatToggle();
      return;
    }
    if (mod && e.key.toLowerCase() === "r") {
      // Reloading the page would be pointless here; this means "fetch new data".
      e.preventDefault();
      void api.syncNow();
      return;
    }
    if (mod || e.altKey || isTyping(e.target) || store.popover || store.accountsOpen) return;
    const shortcuts: Record<string, () => void> = {
      ArrowLeft: () => store.step(-1),
      ArrowRight: () => store.step(1),
      t: () => store.goTo(new Date()),
      d: () => store.setView("day"),
      w: () => store.setView("week"),
      m: () => store.setView("month"),
      l: () => store.setView("list"),
      n: () => store.newEventNow(),
    };
    const shortcut = shortcuts[e.key];
    if (shortcut) {
      // Otherwise "n" also lands in the title field the editor has just focused.
      e.preventDefault();
      shortcut();
    }
  }
</script>

<svelte:window onkeydown={onKeydown} />

<div class="app">
  <Sidebar />
  <main>
    <Toolbar />
    <div class="content">
      {#if store.searchResults}
        <ListView search={store.searchResults} />
      {:else if store.view === "month"}
        <MonthView />
      {:else if store.view === "list"}
        <ListView />
      {:else}
        <TimeGrid />
      {/if}
    </div>
  </main>

  {#if store.popover}
    <EventPopover />
  {/if}
  {#if store.accountsOpen}
    <AccountsSheet />
  {/if}
  {#if store.toast}
    <div class="toast" role="status">{store.toast}</div>
  {/if}
</div>

<style>
  .app {
    display: flex;
    height: 100%;
  }

  main {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
    background: var(--bg);
  }

  .content {
    flex: 1;
    min-height: 0;
    position: relative;
  }

  .toast {
    position: fixed;
    left: 50%;
    bottom: 20px;
    transform: translateX(-50%);
    max-width: min(520px, 80vw);
    padding: 8px 14px;
    border-radius: 9px;
    background: var(--bg-elevated);
    box-shadow: var(--shadow-pop);
    z-index: 60;
  }
</style>
