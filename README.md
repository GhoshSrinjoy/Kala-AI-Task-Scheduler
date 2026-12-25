<div align="center">

<img src="docs/icon.png" width="112" alt="Kala icon: a calendar page with the letter K">

# Kala

**All your calendars in one fast, private desktop app**

*"My calendar just recommended a meeting with myself. Finally, someone gets me."*

[![Build status](https://img.shields.io/github/actions/workflow/status/GhoshSrinjoy/Kala-AI-Task-Scheduler/build.yml?branch=main&style=flat-square&label=build&logo=githubactions&logoColor=white)](https://github.com/GhoshSrinjoy/Kala-AI-Task-Scheduler/actions/workflows/build.yml)
[![Version](https://img.shields.io/github/package-json/v/GhoshSrinjoy/Kala-AI-Task-Scheduler?style=flat-square&label=version&color=e8362e)](package.json)
[![Last commit](https://img.shields.io/github/last-commit/GhoshSrinjoy/Kala-AI-Task-Scheduler?style=flat-square)](https://github.com/GhoshSrinjoy/Kala-AI-Task-Scheduler/commits/main)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
[![Platforms: Windows, macOS and Linux](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-6e6e73?style=flat-square)](#install)

![Tauri 2](https://img.shields.io/badge/Tauri_2-14808C?style=flat-square&logo=tauri&logoColor=white)
![Rust](https://img.shields.io/badge/Rust-B7410E?style=flat-square&logo=rust&logoColor=white)
![Svelte 5](https://img.shields.io/badge/Svelte_5-FF3E00?style=flat-square&logo=svelte&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)

[**Install**](#install) · [Connect your accounts](#connect-your-accounts) · [Chat](#chat) · [Shortcuts](#shortcuts) · [Privacy](#privacy-and-security) · [Build from source](#build-from-source)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/week-dark.png">
  <img src="docs/screenshots/week-light.png" width="900" alt="Kala's week view, with color-coded events from four accounts and a sidebar listing every calendar">
</picture>

</div>

## Features

- 📅 **Every calendar together.** Google (as many accounts as you like), Microsoft 365 and Outlook, iCloud, IONOS, and anything else that speaks CalDAV.
- 🔄 **Two-way sync.** Add, edit, drag or delete an event, and the change goes back to the account it belongs to.
- ⚡ **Small and quick.** The Windows installer is 4 MB. Events are saved on your computer, so your schedule is there as soon as the app opens, even offline.
- 🎥 **One-click joining.** Zoom, Teams, Google Meet and Webex links in an invite become a **Join meeting** button.
- 💬 **Chat beside your calendar.** A floating window for your AI chats, with a button that adds your next 7 days to the message.
- 🔒 **Private.** There is no Kala server, and the app doesn't track you. Your sign-ins are encrypted with a key kept in your system keychain.

You also get day, week, month and list views, search, light and dark mode, and keyboard shortcuts.

## Screenshots

<table>
  <tr>
    <td width="50%" align="center">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/month-dark.png">
        <img src="docs/screenshots/month-light.png" alt="Month view, with multi-day events drawn as bars across the days they cover">
      </picture>
      <br><b>Month view</b>
    </td>
    <td width="50%" align="center">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/event-dark.png">
        <img src="docs/screenshots/event-light.png" alt="An event's details, with a Join meeting button, location, guest replies and notes">
      </picture>
      <br><b>Event details</b>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/accounts-dark.png">
        <img src="docs/screenshots/accounts-light.png" alt="The accounts screen, with three connected accounts and buttons to add more">
      </picture>
      <br><b>Accounts</b>
    </td>
    <td width="50%" align="center">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/list-light.png">
        <img src="docs/screenshots/list-dark.png" alt="List view in the opposite color theme, showing the coming days as an agenda">
      </picture>
      <br><b>List view, in light or dark to match your system</b>
    </td>
  </tr>
</table>

<div align="center"><sub>The accounts and events shown are made up.</sub></div>

## Install

Download the file for your system from the [latest release](https://github.com/GhoshSrinjoy/Kala-AI-Task-Scheduler/releases/latest), then open it.

| System | File | The first time you run it |
| --- | --- | --- |
| Windows 10 or 11 (x64) | `.exe`<br>4 MB | Windows may warn about an unknown publisher. Choose **More info → Run anyway**. |
| macOS 11 or newer | `.dmg`<br>10 MB, for Apple silicon and Intel | macOS blocks the app because it isn't notarized. Try to open it once, then go to **System Settings → Privacy & Security → Open Anyway**. |
| Ubuntu 22.04+ or Debian 12+ (x64) | `.deb`<br>6 MB | Saving accounts needs a keychain service such as GNOME Keyring. |
| Other recent Linux systems (x64) | `.AppImage`<br>84 MB, with its own web engine | Run `chmod +x` on the file before you open it. Saving accounts needs a keychain service such as GNOME Keyring. |

## Connect your accounts

Kala starts with a calendar that lives only on your computer, so you can use it without signing in to anything. To add an account, click the gear at the bottom of the sidebar.

| Account | How you sign in | What you need first |
| --- | --- | --- |
| Google | In your browser | A [client ID](#client-ids-for-google-and-microsoft) |
| Microsoft 365, Outlook, Azure AD | In your browser | A [client ID](#client-ids-for-google-and-microsoft) |
| iCloud | Email and app-specific password | An app-specific password from [account.apple.com](https://account.apple.com), under Sign-In and Security |
| IONOS Mail Business | Email and password | Nothing, just pick your region |
| Nextcloud, Fastmail, Zoho, Yahoo and other CalDAV | Server address, username and password | Your provider's CalDAV address |

If your IONOS calendars don't show up, add them as **Other CalDAV** with the calendar's own address, found under **Properties** in IONOS webmail.

### Client IDs for Google and Microsoft

Both companies only let registered apps connect, so you register your copy of Kala once. It takes a few minutes.

<details>
<summary><b>Google, step by step</b></summary>

1. In [Google Cloud Console](https://console.cloud.google.com/apis/library/calendar-json.googleapis.com), create a project and enable the Google Calendar API.
2. Set up the OAuth consent screen. Add the scopes `calendar.events` and `calendar.calendarlist.readonly`, and add your own address as a test user.
3. Under Credentials, create an OAuth client ID of type **Desktop app**.
4. Paste the client ID and secret into Kala.

While the consent screen is set to **Testing**, Google signs you out every 7 days and allows up to 100 test users. To stay signed in, publish the app. Google then shows an "unverified app" warning until it has reviewed the app, which it requires before you offer it to the public.

</details>

<details>
<summary><b>Microsoft, step by step</b></summary>

1. In the [Entra admin center](https://entra.microsoft.com/#view/Microsoft_AAD_RegisteredApps/ApplicationsListBlade), add a new app registration.
2. Choose **Accounts in any organizational directory and personal Microsoft accounts**.
3. Add a redirect URI of type **Public client/native**: `http://localhost`
4. Under API permissions, add the delegated Microsoft Graph permissions `Calendars.ReadWrite`, `User.Read` and `offline_access`.
5. Paste the Application (client) ID into Kala.

Some organizations need an administrator to approve the app before work accounts can connect.

</details>

Sharing Kala with other people? [Build the client IDs in](#ship-it-with-client-ids-built-in) and they never see this step.

## Chat

Press <kbd>Ctrl</kbd>+<kbd>J</kbd> (<kbd>Cmd</kbd>+<kbd>J</kbd> on macOS) or click the chat icon. A small window opens and stays on top of your other apps. It shows the real ChatGPT or Claude website, so you sign in with your own account and don't need an API key. Switch between the two at the top, or collapse the window to a small bar.

- **Share your schedule.** The calendar button puts your next 7 days into the message box and on your clipboard. It never presses send. It includes times, titles and locations, but never notes or guest lists.
- **If "Continue with Google" is refused,** that's Google blocking sign-in from windows inside other apps. Sign in with your email address instead, or click the open-in-browser button.
- **Apart from that button, chat and calendar are separate.** Kala doesn't read your conversations, and the chat sites can't read your calendar.

## Shortcuts

| Key | Action | Key | Action |
| --- | --- | --- | --- |
| <kbd>D</kbd> <kbd>W</kbd> <kbd>M</kbd> <kbd>L</kbd> | Day, week, month, list | <kbd>T</kbd> | Today |
| <kbd>←</kbd> <kbd>→</kbd> | Previous, next | <kbd>N</kbd> | New event |
| <kbd>Ctrl/Cmd</kbd>+<kbd>F</kbd> | Search | <kbd>Ctrl/Cmd</kbd>+<kbd>J</kbd> | Open or close chat |
| <kbd>Ctrl/Cmd</kbd>+<kbd>R</kbd> | Sync now | <kbd>Esc</kbd> | Close |

With the mouse:

- **Day and week view:** drag across empty space to create an event, drag an event to move it, or drag its bottom edge to change its length. Double-click the all-day row for an all-day event.
- **Month view:** double-click a day to add an event.
- **Sidebar:** right-click a calendar to change its color.

## Good to know

- **Sync** runs every 5 minutes while Kala is open, when you come back to the app, and after every change you make. It covers the last 6 months and the next 18.
- **Offline,** you can still see your schedule. Changing events in an online account needs a connection.
- **Repeating events:** editing or deleting one changes only that occurrence. To change a whole series or create a new one, use your provider's own calendar for now.
- **Guests** are notified when you edit or delete a meeting, just as they would be from your provider's own calendar. You can see guest lists in Kala but not change them.

## Privacy and security

Kala talks directly to your calendar providers. There is no Kala server in between.

```mermaid
flowchart LR
    subgraph computer ["Your computer"]
        events[("Saved events")] <--> app(["Kala"])
        keychain["System keychain"] <--> app
    end
    app <--> google["Google"]
    app <--> microsoft["Microsoft"]
    app <--> caldav["iCloud, IONOS and<br>other CalDAV"]
    style computer fill:none,stroke:#8b949e
```

- **Sign-ins are encrypted** with a key held in your system keychain (Windows Credential Manager, macOS Keychain, or Secret Service on Linux). Google and Microsoft passwords never reach the app.
- **Saved events are not encrypted.** They sit in a local database, so use full-disk encryption if you share your computer.
- **Chat sites are walled off.** They have no access to the app's commands. [Tauri's permission system](src-tauri/capabilities) blocks them, and the app checks again before running any command.
- **Invites are treated as untrusted,** because anyone can send you one. Kala shows them as plain text and only opens `http` and `https` links.
- **CalDAV passwords are only sent over HTTPS,** and never to a different site if the server redirects. The one exception is a server running on your own computer, which can use plain HTTP.

<details>
<summary><b>Where your data is stored</b></summary>

| System | Folder |
| --- | --- |
| Windows | `%APPDATA%\com.ghoshsrinjoy.kala` |
| macOS | `~/Library/Application Support/com.ghoshsrinjoy.kala` |
| Linux | `~/.local/share/com.ghoshsrinjoy.kala` |

Kala also keeps a small log file in your system's usual place for app logs.

</details>

## Build from source

You need [Node.js](https://nodejs.org) 22.12 or newer, [Rust](https://rustup.rs), and the [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/) for your system.

```bash
git clone https://github.com/GhoshSrinjoy/Kala-AI-Task-Scheduler.git
cd Kala-AI-Task-Scheduler
npm install
npm run tauri dev      # run with live reload
npm run tauri build    # create installers
```

On Debian or Ubuntu, install these packages first:

```bash
sudo apt install libwebkit2gtk-4.1-dev libgtk-3-dev librsvg2-dev libdbus-1-dev patchelf pkg-config
```

### Ship it with client IDs built in

Set any of `KALA_GOOGLE_CLIENT_ID`, `KALA_GOOGLE_CLIENT_SECRET` and `KALA_MICROSOFT_CLIENT_ID` before building. The [build workflow](.github/workflows/build.yml) reads repository secrets with the same names. Google doesn't treat a desktop app's client secret as confidential, so building it in is expected.

For installers that open without a warning, you need your own Apple Developer ID and Windows code-signing certificate.

### Run the tests

```bash
npm run check                      # type-check the interface
cd src-tauri && cargo test --lib   # test the backend
```

<details>
<summary><b>Test against a real CalDAV server</b></summary>

These tests change the server's calendar, so they are off by default. Run [Radicale](https://radicale.org) with `htpasswd` sign-in, create a calendar for the test user, and then, from `src-tauri`:

```bash
KALA_TEST_CALDAV_URL=http://127.0.0.1:5232/ KALA_TEST_CALDAV_USER=tester KALA_TEST_CALDAV_PASS=secret \
  cargo test --test caldav_live -- --ignored --test-threads=1
```

</details>

### Project layout

Kala uses Tauri 2, with Rust for the backend and Svelte for the interface. It runs on the web engine already in your system instead of bundling a browser, which keeps it small.

```text
src/                     Interface
  App.svelte             Calendar window
  ChatShell.svelte       Header of the chat window
  components/            Views, event editor, accounts
src-tauri/src/           Backend
  sync.rs                Background sync, with each account kept independent
  providers/             Google, Microsoft Graph and CalDAV clients
  ical.rs                iCalendar parsing, repeating events and safe edits
  oauth.rs               Browser sign-in
  vault.rs               Credential encryption
  chat.rs                Floating chat window
  db.rs                  Saved events (SQLite)
```

## Contributing

Bug reports, ideas and pull requests are welcome. [Open an issue](https://github.com/GhoshSrinjoy/Kala-AI-Task-Scheduler/issues) to start, and [run the tests](#run-the-tests) before sending a pull request.

## License

[MIT](LICENSE) © Srinjoy Ghosh

[See how Kala works, step by step](https://ghoshsrinjoy.github.io/projects/kala/). More of my work: [projects](https://ghoshsrinjoy.github.io/projects/) and [machine learning playgrounds](https://ghoshsrinjoy.github.io/spaces/) that run in your browser.
