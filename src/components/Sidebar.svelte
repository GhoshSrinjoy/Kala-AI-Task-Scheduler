<script lang="ts">
  import { getCurrentWindow } from "@tauri-apps/api/window";
  import { api, errorMessage, type Account } from "../lib/api";
  import { relativeTime } from "../lib/dates";
  import { store } from "../lib/store.svelte";
  import Icon from "./Icon.svelte";
  import MiniMonth from "./MiniMonth.svelte";
  import WindowControls from "./WindowControls.svelte";

  const COLORS = ["#007aff", "#34c759", "#ff9500", "#ff3b30", "#af52de", "#ff2d55", "#5ac8fa", "#a2845e"];
  const win = getCurrentWindow();

  let paletteFor = $state<string | null>(null);
  let now = $state(Date.now());

  $effect(() => {
    const timer = setInterval(() => (now = Date.now()), 30_000);
    return () => clearInterval(timer);
  });

  const groups = $derived(
    store.accounts
      .map((account) => ({ account, calendars: store.calendars.filter((c) => c.accountId === account.id) }))
      .filter((g) => g.calendars.length > 0 || g.account.status !== "ok"),
  );

  const lastSync = $derived.by(() => {
    const times = store.accounts.map((a) => a.lastSync).filter((t): t is number => t !== null);
    return times.length ? Math.max(...times) : null;
  });

  const hasRemoteAccount = $derived(store.accounts.some((a) => a.provider !== "local"));
  const attention = $derived(store.accounts.some((a) => a.status === "needs_auth" || a.status === "error"));
  const offline = $derived(store.accounts.some((a) => a.status === "offline"));

  function accountNote(account: Account) {
    if (account.status === "needs_auth") return "Reconnect needed";
    if (account.status === "error") return "Couldn't sync";
    if (account.status === "offline") return "Offline";
    return null;
  }

  async function toggle(id: string, visible: boolean) {
    try {
      await api.setCalendarVisible(id, visible);
    } catch (e) {
      store.showToast(errorMessage(e));
    }
  }

  async function recolor(id: string, color: string) {
    paletteFor = null;
    try {
      await api.setCalendarColor(id, color);
    } catch (e) {
      store.showToast(errorMessage(e));
    }
  }
</script>

<aside>
  <div class="traffic" data-tauri-drag-region>
    <WindowControls
      onclose={() => win.close()}
      onminimize={() => win.minimize()}
      onmaximize={() => win.toggleMaximize()}
    />
  </div>

  <MiniMonth />

  <nav aria-label="Calendars">
    {#each groups as { account, calendars } (account.id)}
      <div class="group">
        <div class="group-head">
          <span class="group-label" title={account.label}>{account.label}</span>
          {#if accountNote(account)}
            <button class="note" onclick={() => (store.accountsOpen = true)} title={account.lastError ?? ""}>
              {accountNote(account)}
            </button>
          {/if}
        </div>
        {#each calendars as calendar (calendar.id)}
          <div
            class="row event-tint"
            role="group"
            style:--c={calendar.color}
            oncontextmenu={(e) => {
              e.preventDefault();
              paletteFor = paletteFor === calendar.id ? null : calendar.id;
            }}
          >
            <label>
              <input
                type="checkbox"
                checked={calendar.visible}
                onchange={(e) => toggle(calendar.id, e.currentTarget.checked)}
              />
              <span class="check" aria-hidden="true"></span>
              <span class="name" title={calendar.name}>{calendar.name}</span>
            </label>
            {#if calendar.readOnly}
              <span class="lock" title="Read-only"><Icon name="lock" size={10} /></span>
            {/if}
          </div>
          {#if paletteFor === calendar.id}
            <div class="palette" role="group" aria-label="Calendar color">
              {#each COLORS as color}
                <button
                  class="swatch"
                  style:background={color}
                  aria-label="Use color {color}"
                  onclick={() => recolor(calendar.id, color)}
                ></button>
              {/each}
            </div>
          {/if}
        {/each}
      </div>
    {/each}
  </nav>

  <footer>
    <button class="icon-button" title="Accounts" aria-label="Accounts" onclick={() => (store.accountsOpen = true)}>
      <Icon name="gear" size={15} />
    </button>
    {#if hasRemoteAccount}
      <button class="sync" title="Sync now (Ctrl+R)" onclick={() => api.syncNow()}>
        {#if store.syncing}
          <span class="spinner"></span><span>Syncing…</span>
        {:else if attention}
          <span class="warn"><Icon name="warning" size={13} /></span><span>Needs attention</span>
        {:else if offline}
          <span>Offline</span>
        {:else if lastSync}
          <span>Updated {relativeTime(lastSync, now)}</span>
        {/if}
      </button>
    {:else}
      <button class="connect" onclick={() => (store.accountsOpen = true)}>Connect an account</button>
    {/if}
  </footer>
</aside>

<style>
  aside {
    width: 232px;
    flex: none;
    display: flex;
    flex-direction: column;
    background: var(--bg-sidebar);
    border-right: 0.5px solid var(--line-strong);
  }

  .traffic {
    height: 52px;
    flex: none;
    display: flex;
    align-items: center;
    padding-left: 18px;
  }

  nav {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    padding: 14px 12px 8px;
  }

  .group {
    margin-bottom: 14px;
  }

  .group-head {
    display: flex;
    align-items: baseline;
    gap: 6px;
    padding: 0 4px 3px;
  }

  .group-label {
    flex: 1;
    min-width: 0;
    font-size: 11px;
    font-weight: 600;
    color: var(--text-2);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .note {
    font-size: 11px;
    color: var(--danger);
    white-space: nowrap;
  }

  .row {
    display: flex;
    align-items: center;
    border-radius: 5px;
    padding-right: 6px;
  }

  .row:hover {
    background: var(--bg-hover);
  }

  label {
    flex: 1;
    min-width: 0;
    display: flex;
    align-items: center;
    gap: 7px;
    height: 24px;
    padding-left: 4px;
  }

  input[type="checkbox"] {
    position: absolute;
    opacity: 0;
    width: 0;
    height: 0;
    padding: 0;
  }

  .check {
    width: 13px;
    height: 13px;
    border-radius: 4px;
    flex: none;
    box-shadow: inset 0 0 0 1.5px var(--c);
    display: grid;
    place-items: center;
  }

  input:checked + .check {
    background: var(--c);
  }

  input:checked + .check::after {
    content: "";
    width: 7px;
    height: 3.5px;
    border-left: 1.6px solid #fff;
    border-bottom: 1.6px solid #fff;
    transform: translateY(-1px) rotate(-45deg);
  }

  input:focus-visible + .check {
    outline: 2px solid var(--accent);
    outline-offset: 1px;
  }

  .name {
    flex: 1;
    min-width: 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .lock {
    display: flex;
    color: var(--text-3);
  }

  .palette {
    display: flex;
    gap: 5px;
    padding: 4px 4px 6px 24px;
  }

  .swatch {
    width: 16px;
    height: 16px;
    border-radius: 50%;
    box-shadow: inset 0 0 0 0.5px rgba(0, 0, 0, 0.2);
  }

  .swatch:hover {
    transform: scale(1.15);
  }

  footer {
    display: flex;
    align-items: center;
    gap: 4px;
    height: 40px;
    padding: 0 8px;
    flex: none;
    border-top: 0.5px solid var(--line);
  }

  .sync,
  .connect {
    flex: 1;
    min-width: 0;
    display: flex;
    align-items: center;
    gap: 6px;
    height: 26px;
    padding: 0 6px;
    border-radius: 5px;
    font-size: 11px;
    color: var(--text-2);
    white-space: nowrap;
    overflow: hidden;
  }

  .sync:hover,
  .connect:hover {
    background: var(--bg-hover);
  }

  .connect {
    color: var(--accent);
    font-weight: 500;
  }

  .warn {
    display: flex;
    color: var(--danger);
  }
</style>
