<script lang="ts">
  import { onMount } from "svelte";
  import { api, errorKind, errorMessage, type Account, type OAuthConfig } from "../lib/api";
  import { relativeTime } from "../lib/dates";
  import { store } from "../lib/store.svelte";
  import Icon from "./Icon.svelte";

  type Pane =
    | { kind: "list" }
    | { kind: "oauth-setup"; provider: "google" | "microsoft" }
    | { kind: "oauth-waiting"; provider: "google" | "microsoft" }
    | { kind: "caldav"; preset: "ionos" | "icloud" | "other"; server?: string; username?: string };

  // Regional hosts all answer with Open-Xchange CalDAV. A calendar's own address,
  // from Properties in IONOS webmail, is accepted too.
  const IONOS_REGIONS = [
    { label: "Germany (.de)", host: "https://dav.mailbusiness.ionos.de" },
    { label: "United States (.com)", host: "https://dav.mailbusiness.ionos.com" },
    { label: "United Kingdom (.co.uk)", host: "https://dav.mailbusiness.ionos.co.uk" },
    { label: "Spain (.es)", host: "https://dav.mailbusiness.ionos.es" },
    { label: "France (.fr)", host: "https://dav.mailbusiness.ionos.fr" },
    { label: "Canada (.ca)", host: "https://dav.mailbusiness.ionos.ca" },
  ];
  const ICLOUD_HOST = "https://caldav.icloud.com";

  const PROVIDER_NAME = { google: "Google", microsoft: "Microsoft" };

  let pane = $state<Pane>({ kind: "list" });
  let config = $state<OAuthConfig>({ googleClientId: "", googleClientSecret: "", microsoftClientId: "" });
  let error = $state<string | null>(null);
  let busy = $state(false);
  let confirmRemove = $state<string | null>(null);

  let server = $state("");
  let username = $state("");
  let password = $state("");

  const accounts = $derived(store.accounts.filter((a) => a.provider !== "local"));
  const now = Date.now();

  onMount(() => {
    api.getOAuthConfig().then((c) => (config = c)).catch((e) => (error = errorMessage(e)));
    // However the sheet closes, don't leave a sign-in listening in the background.
    return () => {
      if (pane.kind === "oauth-waiting") void api.cancelOAuth();
    };
  });

  function close() {
    store.accountsOpen = false;
  }

  function back() {
    if (pane.kind === "oauth-waiting") void api.cancelOAuth();
    error = null;
    pane = { kind: "list" };
  }

  /** The way out if a saved client ID turns out to be wrong. */
  function changeClientId(provider: "google" | "microsoft") {
    void api.cancelOAuth();
    error = null;
    pane = { kind: "oauth-setup", provider };
  }

  function isConfigured(provider: "google" | "microsoft") {
    return provider === "google" ? !!config.googleClientId : !!config.microsoftClientId;
  }

  function startOAuth(provider: "google" | "microsoft") {
    error = null;
    if (isConfigured(provider)) void runOAuth(provider);
    else pane = { kind: "oauth-setup", provider };
  }

  async function saveAndConnect(provider: "google" | "microsoft") {
    error = null;
    try {
      await api.setOAuthConfig($state.snapshot(config));
    } catch (e) {
      error = errorMessage(e);
      return;
    }
    await runOAuth(provider);
  }

  async function runOAuth(provider: "google" | "microsoft") {
    pane = { kind: "oauth-waiting", provider };
    try {
      await api.connectOAuth(provider);
      pane = { kind: "list" };
    } catch (e) {
      // Backing out already moved the sheet on; don't report that as a failure.
      if (errorKind(e) === "cancelled") return;
      error = errorMessage(e);
      pane = isConfigured(provider) ? { kind: "list" } : { kind: "oauth-setup", provider };
    }
  }

  function startCalDav(preset: "ionos" | "icloud" | "other", account?: Account) {
    error = null;
    password = "";
    username = account?.label ?? "";
    server = account?.serverUrl ?? (preset === "icloud" ? ICLOUD_HOST : preset === "ionos" ? IONOS_REGIONS[0].host : "");
    pane = { kind: "caldav", preset };
  }

  async function connectCalDav(e: SubmitEvent) {
    e.preventDefault();
    busy = true;
    error = null;
    try {
      await api.connectCalDav({ server, username, password });
      password = "";
      pane = { kind: "list" };
    } catch (err) {
      error = errorMessage(err);
    } finally {
      busy = false;
    }
  }

  function reconnect(account: Account) {
    if (account.provider === "google" || account.provider === "microsoft") startOAuth(account.provider);
    else startCalDav("other", account);
  }

  async function remove(account: Account) {
    busy = true;
    error = null;
    try {
      await api.removeAccount(account.id);
      confirmRemove = null;
    } catch (e) {
      error = errorMessage(e);
    } finally {
      busy = false;
    }
  }

  function subtitle(account: Account) {
    if (account.status === "needs_auth") return account.lastError ?? "Reconnect this account.";
    if (account.status === "error") return account.lastError ?? "Couldn't sync.";
    if (account.status === "offline") return "Offline. Showing saved events.";
    const name =
      account.provider === "google"
        ? "Google"
        : account.provider === "microsoft"
          ? "Microsoft"
          : serverName(account.serverUrl);
    return account.lastSync ? `${name} · updated ${relativeTime(account.lastSync, now)}` : name;
  }

  function serverName(url: string | null) {
    if (!url) return "CalDAV";
    try {
      const host = new URL(url).hostname;
      if (host.includes("ionos")) return "IONOS";
      if (host.includes("icloud")) return "iCloud";
      return host;
    } catch {
      return "CalDAV";
    }
  }

  function initial(account: Account) {
    if (account.provider === "google") return "G";
    if (account.provider === "microsoft") return "M";
    return serverName(account.serverUrl).charAt(0).toUpperCase();
  }

  const heading = $derived.by(() => {
    switch (pane.kind) {
      case "list":
        return "Accounts";
      case "oauth-setup":
      case "oauth-waiting":
        return `Connect ${PROVIDER_NAME[pane.provider]}`;
      case "caldav":
        return pane.preset === "ionos" ? "Connect IONOS" : pane.preset === "icloud" ? "Connect iCloud" : "Connect a CalDAV account";
    }
  });
</script>

<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
<div class="scrim" onpointerdown={(e) => e.target === e.currentTarget && close()}>
  <div class="sheet" role="dialog" aria-modal="true" aria-label={heading}>
    <header>
      {#if pane.kind !== "list"}
        <button class="icon-button" aria-label="Back" onclick={back}><Icon name="chevronLeft" size={14} /></button>
      {/if}
      <h2>{heading}</h2>
      <button class="icon-button" aria-label="Close" onclick={close}><Icon name="close" size={14} /></button>
    </header>

    <div class="body">
      {#if error}<p class="error-text banner">{error}</p>{/if}

      {#if pane.kind === "list"}
        {#if accounts.length}
          <ul class="accounts">
            {#each accounts as account (account.id)}
              <li>
                <span class="avatar" class:alert={account.status === "needs_auth" || account.status === "error"}>
                  {initial(account)}
                </span>
                <div class="who">
                  <div class="label" title={account.label}>{account.label}</div>
                  <div class="sub" class:alert-text={account.status === "needs_auth" || account.status === "error"}>
                    {subtitle(account)}
                  </div>
                </div>
                {#if confirmRemove === account.id}
                  <button class="push-button" disabled={busy} onclick={() => (confirmRemove = null)}>Keep</button>
                  <button class="push-button danger" disabled={busy} onclick={() => remove(account)}>Remove</button>
                {:else}
                  {#if account.status === "needs_auth"}
                    <button class="push-button primary" onclick={() => reconnect(account)}>Reconnect</button>
                  {/if}
                  <button
                    class="icon-button"
                    title="Remove account"
                    aria-label="Remove {account.label}"
                    onclick={() => (confirmRemove = account.id)}
                  >
                    <Icon name="trash" size={14} />
                  </button>
                {/if}
              </li>
            {/each}
          </ul>
        {/if}

        <h3>{accounts.length ? "Add another" : "Add an account"}</h3>
        <div class="providers">
          <button class="provider" onclick={() => startOAuth("google")}>
            <span class="avatar">G</span><span><b>Google</b><small>Add as many as you like</small></span>
          </button>
          <button class="provider" onclick={() => startOAuth("microsoft")}>
            <span class="avatar">M</span><span><b>Microsoft</b><small>Outlook, Microsoft 365, Azure AD</small></span>
          </button>
          <button class="provider" onclick={() => startCalDav("ionos")}>
            <span class="avatar">I</span><span><b>IONOS</b><small>Mail Business calendars</small></span>
          </button>
          <button class="provider" onclick={() => startCalDav("icloud")}>
            <span class="avatar">i</span><span><b>iCloud</b><small>With an app-specific password</small></span>
          </button>
          <button class="provider wide" onclick={() => startCalDav("other")}>
            <span class="avatar">D</span><span><b>Other CalDAV</b><small>Nextcloud, Fastmail, Zoho, Yahoo and more</small></span>
          </button>
        </div>
        <p class="hint privacy">
          Google and Microsoft sign in through your browser, so Kala never sees those passwords. Everything stays on
          this computer, with credentials encrypted under a key in your system keychain.
        </p>
      {:else if pane.kind === "oauth-waiting"}
        <div class="waiting">
          <span class="spinner"></span>
          <p>Finish signing in with {PROVIDER_NAME[pane.provider]} in your browser.</p>
          <button class="push-button" onclick={back}>Cancel</button>
          <button class="link small" onclick={() => pane.kind === "oauth-waiting" && changeClientId(pane.provider)}>
            Browser showing an error? Change the client ID
          </button>
        </div>
      {:else if pane.kind === "oauth-setup" && pane.provider === "google"}
        <p class="lead">Google requires each app to have its own client ID. It takes a few minutes, once.</p>
        <ol>
          <li>
            In
            <button class="link" onclick={() => api.openUrl("https://console.cloud.google.com/apis/library/calendar-json.googleapis.com")}>
              Google Cloud Console
            </button>, create a project and enable the Google Calendar API.
          </li>
          <li>Set up the OAuth consent screen and add your address as a test user.</li>
          <li>Under Credentials, create an OAuth client ID of type <b>Desktop app</b>.</li>
          <li>Paste its values below.</li>
        </ol>
        <form class="stack" onsubmit={(e) => { e.preventDefault(); void saveAndConnect("google"); }}>
          <label>Client ID<input bind:value={config.googleClientId} spellcheck="false" autocomplete="off" required /></label>
          <label>Client secret<input bind:value={config.googleClientSecret} spellcheck="false" autocomplete="off" /></label>
          <div class="actions"><button class="push-button primary" type="submit">Save and connect</button></div>
        </form>
      {:else if pane.kind === "oauth-setup"}
        <p class="lead">Microsoft requires each app to be registered. It takes a few minutes, once.</p>
        <ol>
          <li>
            In the
            <button class="link" onclick={() => api.openUrl("https://entra.microsoft.com/#view/Microsoft_AAD_RegisteredApps/ApplicationsListBlade")}>
              Entra admin center
            </button>, add a new app registration.
          </li>
          <li>Choose accounts in <b>any organizational directory and personal Microsoft accounts</b>.</li>
          <li>Add a redirect URI of type <b>Public client/native</b>: <code class="selectable">http://localhost</code></li>
          <li>Paste the Application (client) ID below.</li>
        </ol>
        <form class="stack" onsubmit={(e) => { e.preventDefault(); void saveAndConnect("microsoft"); }}>
          <label>Application (client) ID<input bind:value={config.microsoftClientId} spellcheck="false" autocomplete="off" required /></label>
          <div class="actions"><button class="push-button primary" type="submit">Save and connect</button></div>
        </form>
      {:else if pane.kind === "caldav"}
        <form class="stack" onsubmit={connectCalDav}>
          {#if pane.preset === "ionos"}
            <label>
              Region
              <select bind:value={server}>
                {#each IONOS_REGIONS as region}
                  <option value={region.host}>{region.label}</option>
                {/each}
              </select>
            </label>
            <label>Email address<input type="email" bind:value={username} spellcheck="false" autocomplete="off" required /></label>
            <label>Email password<input type="password" bind:value={password} autocomplete="off" required /></label>
            <p class="hint">
              Works with IONOS Mail Business. If your calendars don't appear, paste a calendar's own address from
              Properties in IONOS webmail using “Other CalDAV”.
            </p>
          {:else if pane.preset === "icloud"}
            <label>Apple Account email<input type="email" bind:value={username} spellcheck="false" autocomplete="off" required /></label>
            <label>App-specific password<input type="password" bind:value={password} autocomplete="off" required /></label>
            <p class="hint">
              Create one at
              <button type="button" class="link" onclick={() => api.openUrl("https://account.apple.com")}>account.apple.com</button>
              under Sign-In and Security. Your normal Apple password won't work here.
            </p>
          {:else}
            <label>Server address<input bind:value={server} placeholder="https://caldav.example.com" spellcheck="false" autocomplete="off" required /></label>
            <label>Username<input bind:value={username} spellcheck="false" autocomplete="off" required /></label>
            <label>Password<input type="password" bind:value={password} autocomplete="off" required /></label>
          {/if}
          <div class="actions">
            <button class="push-button primary" type="submit" disabled={busy}>
              {#if busy}<span class="spinner"></span>Connecting…{:else}Connect{/if}
            </button>
          </div>
        </form>
      {/if}
    </div>
  </div>
</div>

<style>
  .scrim {
    position: fixed;
    inset: 0;
    z-index: 40;
    display: grid;
    place-items: center;
    background: rgba(0, 0, 0, 0.22);
  }

  .sheet {
    width: min(520px, calc(100vw - 40px));
    max-height: calc(100vh - 60px);
    display: flex;
    flex-direction: column;
    background: var(--bg-elevated);
    border-radius: 14px;
    box-shadow: var(--shadow-pop);
    animation: pop-in 0.14s ease-out;
    overflow: hidden;
  }

  header {
    display: flex;
    align-items: center;
    gap: 4px;
    height: 48px;
    padding: 0 10px 0 12px;
    flex: none;
    border-bottom: 0.5px solid var(--line);
  }

  h2 {
    flex: 1;
    margin: 0 0 0 4px;
    font-size: 14px;
    font-weight: 600;
  }

  .body {
    padding: 14px 16px 18px;
    overflow-y: auto;
  }

  .banner {
    margin: 0 0 10px;
    padding: 7px 10px;
    border-radius: 7px;
    background: color-mix(in srgb, var(--danger) 10%, transparent);
  }

  .accounts {
    list-style: none;
    margin: 0 0 16px;
    padding: 0;
    border-radius: 9px;
    background: var(--bg-field);
  }

  .accounts li {
    display: flex;
    align-items: center;
    gap: 9px;
    padding: 8px 10px;
  }

  .accounts li + li {
    border-top: 0.5px solid var(--line);
  }

  .avatar {
    width: 28px;
    height: 28px;
    border-radius: 7px;
    flex: none;
    display: grid;
    place-items: center;
    font-weight: 600;
    background: var(--bg-active);
    color: var(--text-2);
  }

  .avatar.alert {
    background: color-mix(in srgb, var(--danger) 18%, transparent);
    color: var(--danger);
  }

  .who {
    flex: 1;
    min-width: 0;
  }

  .label {
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .sub {
    font-size: 11.5px;
    color: var(--text-2);
    overflow-wrap: anywhere;
  }

  .alert-text {
    color: var(--danger);
  }

  h3 {
    margin: 0 0 8px;
    font-size: 12px;
    font-weight: 600;
    color: var(--text-2);
  }

  .providers {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 7px;
  }

  .provider {
    display: flex;
    align-items: center;
    gap: 9px;
    padding: 9px 10px;
    border-radius: 9px;
    background: var(--bg-field);
    text-align: left;
  }

  .provider:hover {
    background: var(--bg-active);
  }

  .provider.wide {
    grid-column: 1 / -1;
  }

  .provider b {
    display: block;
    font-weight: 500;
  }

  .provider small {
    display: block;
    font-size: 11px;
    color: var(--text-2);
  }

  .privacy {
    margin: 14px 0 0;
    line-height: 1.45;
  }

  .waiting {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
    padding: 22px 0 10px;
    text-align: center;
  }

  .waiting p {
    margin: 0;
  }

  .lead {
    margin: 0 0 8px;
  }

  ol {
    margin: 0 0 14px;
    padding-left: 20px;
    color: var(--text-2);
    line-height: 1.55;
  }

  ol b {
    color: var(--text);
    font-weight: 500;
  }

  code {
    font-size: 12px;
    padding: 1px 4px;
    border-radius: 4px;
    background: var(--bg-field);
    color: var(--text);
  }

  .link {
    display: inline;
    color: var(--accent);
    cursor: pointer;
  }

  .link:hover {
    text-decoration: underline;
  }

  .link.small {
    font-size: 11.5px;
  }

  .stack {
    display: flex;
    flex-direction: column;
    gap: 9px;
  }

  .stack label {
    display: flex;
    flex-direction: column;
    gap: 3px;
    font-size: 12px;
    color: var(--text-2);
  }

  .stack input,
  .stack select {
    color: var(--text);
    font-size: 13px;
    height: 28px;
  }

  .stack .hint {
    margin: 0;
    line-height: 1.45;
  }

  .actions {
    display: flex;
    justify-content: flex-end;
    margin-top: 3px;
  }
</style>
