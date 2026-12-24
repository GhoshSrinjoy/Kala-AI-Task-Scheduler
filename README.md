# Kala

*"My calendar just recommended a meeting with myself. Finally, someone gets me."*

A fast, minimal desktop calendar for Windows, macOS and Linux. It brings all your accounts into one place and keeps ChatGPT and Claude a keystroke away.

- **All your calendars together:** any number of Google accounts, Microsoft 365 / Outlook / Azure AD, IONOS, iCloud, and anything else that speaks CalDAV.
- **Two-way:** add, edit, drag and delete events, and the change goes back to the account it belongs to.
- **Works offline:** events are cached locally, so the app opens instantly and stays useful without a connection.
- **Chat beside your calendar:** a small floating window with the real ChatGPT and Claude sites. Sign in on the site itself, with no API key. One click adds your agenda to the message.

Day, week, month and list views, search, dark mode, join-meeting buttons, and a very small download.

## Install

Download the installer for your system from the [Actions](../../actions) artifacts or Releases page:

| System | File | First launch |
| --- | --- | --- |
| Windows 10/11 | `Kala_<version>_x64-setup.exe` | SmartScreen may warn about an unknown publisher: **More info → Run anyway** |
| macOS 11+ | `Kala_<version>_universal.dmg` | The build isn't notarized: try to open it once, then **System Settings → Privacy & Security → Open Anyway** |
| Linux | `.deb` (about 6 MB) or `.AppImage` (about 100 MB, bundles its own web engine) | Needs a Secret Service keychain such as GNOME Keyring to store accounts |

## Connecting accounts

Open the gear at the bottom of the sidebar.

| Account | How it signs in | What you need |
| --- | --- | --- |
| Google (add several) | Your browser | A Google client ID, below |
| Microsoft / Azure AD | Your browser | A Microsoft client ID, below |
| IONOS Mail Business | Email and password | Pick your region |
| iCloud | Email and [app-specific password](https://account.apple.com) | |
| Other CalDAV | Server, username, password | Nextcloud, Fastmail, Zoho, Yahoo and others |

If IONOS doesn't list your calendars automatically, use **Other CalDAV** with the calendar's own address from **Properties** in IONOS webmail.

### Client IDs for Google and Microsoft

Both companies require every app to be registered. This takes a few minutes and is done once. If you build Kala for other people, set these at build time and they never see this step (see [Building](#building)).

#### Google

1. In [Google Cloud Console](https://console.cloud.google.com/apis/library/calendar-json.googleapis.com), create a project and enable the Google Calendar API.
2. Configure the OAuth consent screen. Add the scopes `calendar.events` and `calendar.calendarlist.readonly`, and add your address as a test user.
3. Create credentials → OAuth client ID → **Desktop app**.
4. Paste the client ID and secret into Kala.

While the consent screen is in **Testing**, Google expires sign-ins after 7 days and limits you to 100 test users. For lasting access, publish the app. Google shows an "unverified app" warning until it has been through their verification, which is required before offering it to the public.

#### Microsoft

1. In the [Entra admin center](https://entra.microsoft.com/#view/Microsoft_AAD_RegisteredApps/ApplicationsListBlade), add a new app registration.
2. Choose **Accounts in any organizational directory and personal Microsoft accounts**.
3. Add a redirect URI of type **Public client/native**: `http://localhost`
4. Under API permissions, add the delegated Microsoft Graph permissions `Calendars.ReadWrite`, `User.Read` and `offline_access`.
5. Paste the Application (client) ID into Kala.

Some organizations require an administrator to approve third-party apps before work accounts can connect.

## Chat

Press **Ctrl/Cmd+J** or the chat icon. The window floats above other apps and collapses to a small pill. Switch between ChatGPT and Claude at the top, and click the active tab to return to that site's home page.

- **Signing in:** you use the real sites, under your own subscription and their terms. The session is remembered.
- **"Continue with Google" may be refused** inside the window, because Google blocks sign-in from embedded browsers. Use your email address on the site instead, or the open-in-browser button to use the site in your normal browser.
- **The calendar button** puts your next 7 days into the message box, and on the clipboard in case a site redesign stops it landing there. It never presses send. Only times, titles and locations are included, never notes or guest lists.

Chat isn't connected to the calendar otherwise: Kala doesn't read your conversations, and the sites can't read your calendar.

## Shortcuts

| Key | Action | Key | Action |
| --- | --- | --- | --- |
| `D` `W` `M` `L` | Day, week, month, list | `T` | Today |
| `←` `→` | Previous, next | `N` | New event |
| `Ctrl/Cmd+F` | Search | `Ctrl/Cmd+J` | Chat |
| `Ctrl/Cmd+R` | Sync now | `Esc` | Close |

In week and day view, drag on empty space to create an event, drag an event to move it, and drag its bottom edge to resize it. Double-click a day in month view to add an event. Right-click a calendar in the sidebar to change its color.

## Good to know

- **Sync:** every 5 minutes while open, when you return to the app, and after any change. It covers 6 months back and 18 months ahead.
- **Repeating events:** edits and deletes apply to that one occurrence. Change a whole series, or create a new repeating event, in the provider's own calendar for now.
- **Guests:** editing or deleting a meeting that has guests notifies them, as it would in the provider's own calendar. Guest lists are read-only in Kala.

## Privacy and security

Everything stays on your computer; there is no Kala server.

- **Credentials** are encrypted with a key held in your system keychain (Windows Credential Manager, macOS Keychain, or Secret Service on Linux). Google and Microsoft passwords never reach the app.
- **Cached events** are stored unencrypted in a local database, so full-disk encryption is worth having on a shared machine.
- **Chat sites are walled off.** They run as remote content with no access to the app's commands, and this is enforced twice: by Tauri's capability system (see [`src-tauri/capabilities/`](src-tauri/capabilities)) and again in the command handler.
- **Invite contents are treated as untrusted**, since anyone can send you an invite. Text is displayed as plain text, HTML is stripped, and only `http` and `https` links can be opened.
- **CalDAV passwords** are only sent over HTTPS, and not across a redirect to a different site.

Data lives in your system's app-data folder under `com.ghoshsrinjoy.kala`, along with a small log file.

## Building

You need [Node.js](https://nodejs.org) 22.12 or newer, [Rust](https://rustup.rs), and your platform's [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/). On Linux, also install `libdbus-1-dev`.

```bash
npm install
npm run tauri dev      # run with live reload
npm run tauri build    # produce installers
```

To ship with client IDs built in, set any of `KALA_GOOGLE_CLIENT_ID`, `KALA_GOOGLE_CLIENT_SECRET` and `KALA_MICROSOFT_CLIENT_ID` before building. Google treats desktop client secrets as not actually secret, so this is expected practice. [`.github/workflows/build.yml`](.github/workflows/build.yml) builds all three platforms and reads them from repository secrets of the same names.

For signed, trusted installers you need your own Apple Developer ID and Windows code-signing certificate.

### Tests

```bash
npm run check                      # type-check the frontend
cd src-tauri && cargo test --lib   # backend, including HTTP behaviour against a local socket
```

The CalDAV client also has tests against a real server, ignored by default because they modify its calendar. With [Radicale](https://radicale.org) running, using `htpasswd` auth and a calendar created for the user:

```bash
KALA_TEST_CALDAV_URL=http://127.0.0.1:5232/ KALA_TEST_CALDAV_USER=tester KALA_TEST_CALDAV_PASS=secret \
  cargo test --test caldav_live -- --ignored --test-threads=1
```

### How it's put together

Tauri 2 with Rust on the backend and Svelte on the front, using the system's own web engine rather than bundling a browser.

```text
src/                     Svelte interface
  ChatShell.svelte       Header of the chat window
src-tauri/src/
  sync.rs                Background sync; one account's failure stays its own
  providers/             Google, Microsoft Graph and CalDAV clients
  ical.rs                iCalendar parsing, recurrence, and non-destructive edits
  oauth.rs               Browser sign-in with PKCE and a loopback listener
  vault.rs               Credential encryption
  chat.rs                The floating chat window
  db.rs                  SQLite cache
```

## License

MIT. See [LICENSE](LICENSE).
