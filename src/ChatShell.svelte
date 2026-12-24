<script lang="ts">
  import { onMount } from "svelte";
  import { listen } from "@tauri-apps/api/event";
  import { api, errorMessage, type ChatSite, type ChatSnapshot } from "./lib/api";
  import { isMac } from "./lib/platform";
  import Icon from "./components/Icon.svelte";
  import WindowControls from "./components/WindowControls.svelte";

  const SITES: { id: ChatSite; label: string }[] = [
    { id: "chatgpt", label: "ChatGPT" },
    { id: "claude", label: "Claude" },
  ];

  let chat = $state<ChatSnapshot>({ site: "chatgpt", collapsed: false });
  let flash = $state<string | null>(null);
  let flashTimer: ReturnType<typeof setTimeout> | undefined;

  onMount(() => {
    api.chatState().then((s) => (chat = s));
    const stop = listen<ChatSnapshot>("chat-state", (e) => {
      chat = e.payload;
    });
    return () => {
      void stop.then((f) => f());
    };
  });

  function say(message: string) {
    flash = message;
    clearTimeout(flashTimer);
    flashTimer = setTimeout(() => (flash = null), 3500);
  }

  async function shareAgenda() {
    try {
      await api.chatShareAgenda();
      say("Agenda added. Paste it if it isn't in the box.");
    } catch (e) {
      say(errorMessage(e));
    }
  }

  async function run<T>(action: () => Promise<T>) {
    try {
      await action();
    } catch (e) {
      say(errorMessage(e));
    }
  }
</script>

<header class:mac={isMac} class:collapsed={chat.collapsed} data-tauri-drag-region>
  <WindowControls
    onclose={() => run(api.chatClose)}
    onminimize={() => run(() => api.chatSetCollapsed(!chat.collapsed))}
  />

  <div class="segmented" role="tablist" aria-label="Chat service">
    {#each SITES as site}
      <button
        role="tab"
        aria-selected={chat.site === site.id}
        class:on={chat.site === site.id}
        onclick={() => run(() => api.chatSelect(site.id))}
      >
        {site.label}
      </button>
    {/each}
  </div>

  <div class="spacer" data-tauri-drag-region></div>

  {#if !chat.collapsed}
    <button class="icon-button" title="Add my agenda to the message" aria-label="Add my agenda to the message" onclick={shareAgenda}>
      <Icon name="calendarPlus" size={15} />
    </button>
    <button class="icon-button" title="Open in browser" aria-label="Open in browser" onclick={() => run(api.chatOpenExternal)}>
      <Icon name="external" size={14} />
    </button>
  {/if}
  <button
    class="icon-button"
    title={chat.collapsed ? "Expand" : "Collapse"}
    aria-label={chat.collapsed ? "Expand" : "Collapse"}
    onclick={() => run(() => api.chatSetCollapsed(!chat.collapsed))}
  >
    <Icon name={chat.collapsed ? "chevronUp" : "chevronDown"} size={14} />
  </button>
</header>

{#if flash}
  <div class="flash" role="status">{flash}</div>
{/if}

<style>
  header {
    position: fixed;
    inset: 0;
    display: flex;
    align-items: center;
    gap: 9px;
    padding: 0 8px 0 13px;
    background: var(--bg-sidebar);
    border-bottom: 0.5px solid var(--line-strong);
  }

  header.mac {
    padding-left: 76px;
  }

  header.collapsed {
    border-bottom: 0;
  }

  .spacer {
    flex: 1;
    align-self: stretch;
  }

  header .icon-button {
    margin-left: -6px;
  }

  .flash {
    position: fixed;
    right: 8px;
    top: 6px;
    bottom: 6px;
    display: flex;
    align-items: center;
    padding: 0 10px;
    border-radius: 6px;
    background: var(--bg-elevated);
    box-shadow: var(--shadow-pop);
    font-size: 11.5px;
    white-space: nowrap;
  }
</style>
