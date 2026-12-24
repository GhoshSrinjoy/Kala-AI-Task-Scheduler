<script lang="ts">
  import { api, errorKind, errorMessage, type CalEvent, type EventDraft } from "../lib/api";
  import {
    addDays,
    dateInputToUtc,
    describeWhen,
    eventDayRange,
    fromInputs,
    toDateInput,
    toTimeInput,
  } from "../lib/dates";
  import { store } from "../lib/store.svelte";
  import Icon from "./Icon.svelte";

  const WIDTH = 330;
  const MARGIN = 12;
  const URL_PATTERN = /(https?:\/\/[^\s<>"')\]]+)/g;

  const popover = $derived(store.popover!);
  let card: HTMLDivElement | undefined = $state();
  let position = $state({ left: -9999, top: -9999 });

  // Measured after render so the card can sit beside what was clicked without
  // ever hanging off the window.
  $effect(() => {
    void popover;
    if (!card) return;
    const height = card.offsetHeight;
    const anchor = popover.anchor;
    const { innerWidth: vw, innerHeight: vh } = window;
    if (!anchor) {
      position = { left: (vw - WIDTH) / 2, top: Math.max(MARGIN, (vh - height) / 2) };
      return;
    }
    const fitsRight = anchor.right + MARGIN + WIDTH <= vw - MARGIN;
    const fitsLeft = anchor.left - MARGIN - WIDTH >= MARGIN;
    const left = fitsRight
      ? anchor.right + MARGIN
      : fitsLeft
        ? anchor.left - MARGIN - WIDTH
        : Math.max(MARGIN, Math.min(anchor.left, vw - WIDTH - MARGIN));
    const top = Math.max(MARGIN, Math.min(anchor.top - 8, vh - height - MARGIN));
    position = { left, top };
  });

  // ---- details ----

  const detailEvent = $derived(popover.kind === "details" ? popover.event : null);
  const detailCalendar = $derived(detailEvent ? store.calendarById.get(detailEvent.calendarId) : undefined);
  let confirmingDelete = $state(false);
  let busy = $state(false);
  let error = $state<string | null>(null);

  function linkify(text: string): { text: string; href?: string }[] {
    return text.split(URL_PATTERN).map((part, i) => (i % 2 === 1 ? { text: part, href: part } : { text: part }));
  }

  function open(url: string) {
    api.openUrl(url).catch((e) => store.showToast(errorMessage(e)));
  }

  function statusLabel(status: string | null) {
    switch (status) {
      case "accepted":
        return "Accepted";
      case "declined":
        return "Declined";
      case "tentative":
      case "tentativelyAccepted":
      case "tentativelyaccepted":
        return "Maybe";
      default:
        return "";
    }
  }

  async function remove(event: CalEvent) {
    busy = true;
    error = null;
    try {
      await api.deleteEvent(event.id);
      store.popover = null;
    } catch (e) {
      error = errorMessage(e);
    } finally {
      busy = false;
    }
  }

  // ---- editor ----

  const editing = $derived(popover.kind === "editor" ? popover : null);
  const isNew = $derived(editing?.event === null);

  let title = $state("");
  let location = $state("");
  let notes = $state("");
  let calendarId = $state("");
  let allDay = $state(false);
  let startDate = $state("");
  let startTime = $state("");
  let endDate = $state("");
  let endTime = $state("");
  let loadedFor: EventDraft | null = null;

  function loadDraft(draft: EventDraft) {
    title = draft.title;
    location = draft.location;
    notes = draft.notes;
    calendarId = draft.calendarId;
    allDay = draft.allDay;
    if (draft.allDay) {
      const { start, end } = eventDayRange({ ...draft, allDay: true } as CalEvent);
      startDate = toDateInput(start);
      endDate = toDateInput(addDays(end, -1));
      startTime = "09:00";
      endTime = "10:00";
    } else {
      const s = new Date(draft.start);
      const e = new Date(draft.end);
      startDate = toDateInput(s);
      startTime = toTimeInput(s);
      endDate = toDateInput(e);
      endTime = toTimeInput(e);
    }
    error = null;
  }

  $effect.pre(() => {
    const current = editing?.draft ?? null;
    if (current && current !== loadedFor) {
      loadedFor = current;
      loadDraft(current);
    }
  });

  // Moving the start carries the end along, keeping the duration, as in Apple's Calendar.
  function onStartChange(previousDate: string, previousTime: string) {
    if (allDay) {
      if (endDate < startDate) endDate = startDate;
      return;
    }
    const before = fromInputs(previousDate, previousTime);
    const after = fromInputs(startDate, startTime);
    const end = fromInputs(endDate, endTime);
    if (!before || !after || !end) return;
    const moved = new Date(end.getTime() + (after.getTime() - before.getTime()));
    endDate = toDateInput(moved);
    endTime = toTimeInput(moved);
  }

  function buildDraft(): EventDraft | string {
    let start: number | null;
    let end: number | null;
    if (allDay) {
      start = dateInputToUtc(startDate);
      end = dateInputToUtc(endDate, 1);
    } else {
      start = fromInputs(startDate, startTime)?.getTime() ?? null;
      end = fromInputs(endDate, endTime)?.getTime() ?? null;
    }
    if (start === null || end === null) return "Enter a valid date and time.";
    if (end < start || (allDay && end === start)) return "The event has to end after it starts.";
    return { calendarId, title, allDay, start, end, location, notes };
  }

  async function save(e: SubmitEvent) {
    e.preventDefault();
    const draft = buildDraft();
    if (typeof draft === "string") {
      error = draft;
      return;
    }
    busy = true;
    error = null;
    try {
      if (editing?.event) await api.updateEvent(editing.event.id, draft);
      else await api.createEvent(draft);
      store.popover = null;
    } catch (err) {
      error = errorMessage(err);
      if (errorKind(err) === "conflict") store.popover = null;
      if (errorKind(err) === "conflict") store.showToast(error);
    } finally {
      busy = false;
    }
  }
</script>

<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
<div class="backdrop" onpointerdown={() => (store.popover = null)}></div>

<div
  bind:this={card}
  class="card"
  role="dialog"
  aria-modal="true"
  aria-label={detailEvent ? detailEvent.title : isNew ? "New event" : "Edit event"}
  style:left="{position.left}px"
  style:top="{position.top}px"
  style:width="{WIDTH}px"
>
  {#if detailEvent}
    <div class="details">
      <div class="title-row">
        <span class="color" style:background={detailCalendar?.color ?? "#8e8e93"}></span>
        <h3 class="selectable">{detailEvent.title}</h3>
      </div>

      <div class="when selectable">{describeWhen(detailEvent)}</div>

      {#if detailEvent.meetingUrl}
        <button class="push-button primary join" onclick={() => open(detailEvent.meetingUrl!)}>
          <Icon name="video" size={14} /> Join meeting
        </button>
      {/if}

      {#if detailEvent.recurring}
        <div class="line muted">
          <Icon name="repeat" size={13} />
          <span>Repeats. Changes here affect only this occurrence.</span>
        </div>
      {/if}
      {#if detailEvent.location}
        <div class="line selectable"><Icon name="pin" size={13} /><span>{detailEvent.location}</span></div>
      {/if}
      {#if detailEvent.organizer}
        <div class="line muted"><Icon name="people" size={13} /><span>Organized by {detailEvent.organizer}</span></div>
      {/if}
      {#if detailEvent.attendees.length}
        <div class="attendees selectable">
          {#each detailEvent.attendees.slice(0, 12) as person}
            <div class="attendee">
              <span class="attendee-name">{person.name ?? person.email ?? "Guest"}</span>
              <span class="attendee-status">{statusLabel(person.status)}</span>
            </div>
          {/each}
          {#if detailEvent.attendees.length > 12}
            <div class="attendee-more">and {detailEvent.attendees.length - 12} more</div>
          {/if}
        </div>
      {/if}
      {#if detailEvent.notes}
        <!-- Invite text is untrusted: plain text nodes only, and links go through the backend's web-only check. -->
        <div class="notes selectable">
          {#each linkify(detailEvent.notes) as part}
            {#if part.href}
              <button class="link" onclick={() => open(part.href!)}>{part.text}</button>
            {:else}{part.text}{/if}
          {/each}
        </div>
      {/if}

      <div class="calendar-name muted">{detailCalendar?.name ?? ""}</div>

      {#if error}<div class="error-text">{error}</div>{/if}

      {#if confirmingDelete}
        <div class="confirm">
          <span>
            Delete {detailEvent.recurring ? "this occurrence" : "this event"}?
            {#if detailEvent.attendees.length}Guests will be notified.{/if}
          </span>
          <div class="actions">
            <button class="push-button" disabled={busy} onclick={() => (confirmingDelete = false)}>Keep</button>
            <button class="push-button danger" disabled={busy} onclick={() => remove(detailEvent)}>
              {#if busy}<span class="spinner"></span>{/if}Delete
            </button>
          </div>
        </div>
      {:else}
        <div class="actions spread">
          {#if detailEvent.webUrl}
            <button class="icon-button" title="Open on the web" aria-label="Open on the web" onclick={() => open(detailEvent.webUrl!)}>
              <Icon name="external" size={14} />
            </button>
          {/if}
          <div class="grow"></div>
          {#if !detailCalendar?.readOnly}
            <button class="icon-button" title="Delete" aria-label="Delete" onclick={() => (confirmingDelete = true)}>
              <Icon name="trash" size={14} />
            </button>
            <button class="push-button" onclick={() => store.edit(detailEvent, popover.anchor)}>Edit</button>
          {/if}
        </div>
      {/if}
    </div>
  {:else if editing}
    <form class="editor" onsubmit={save}>
      <!-- svelte-ignore a11y_autofocus -->
      <input class="title-input" placeholder="New Event" aria-label="Title" bind:value={title} autofocus />
      <input placeholder="Add location or video link" aria-label="Location" bind:value={location} />

      <label class="toggle">
        <input type="checkbox" bind:checked={allDay} />
        <span class="switch" aria-hidden="true"></span>
        All-day
      </label>

      <div class="when-grid" class:all-day={allDay}>
        <span class="field-label">Starts</span>
        <input
          type="date"
          aria-label="Start date"
          bind:value={startDate}
          onfocus={(e) => (e.currentTarget.dataset.before = startDate)}
          onchange={(e) => {
            onStartChange(e.currentTarget.dataset.before ?? startDate, startTime);
            e.currentTarget.dataset.before = startDate;
          }}
        />
        {#if !allDay}
          <input
            type="time"
            aria-label="Start time"
            bind:value={startTime}
            onfocus={(e) => (e.currentTarget.dataset.before = startTime)}
            onchange={(e) => {
              onStartChange(startDate, e.currentTarget.dataset.before ?? startTime);
              e.currentTarget.dataset.before = startTime;
            }}
          />
        {/if}
        <span class="field-label">Ends</span>
        <input type="date" aria-label="End date" bind:value={endDate} />
        {#if !allDay}
          <input type="time" aria-label="End time" bind:value={endTime} />
        {/if}
      </div>

      {#if isNew}
        <label class="calendar-field">
          <span class="field-label">Calendar</span>
          <select bind:value={calendarId}>
            {#each store.writableCalendars as calendar (calendar.id)}
              <option value={calendar.id}>{calendar.name}</option>
            {/each}
          </select>
        </label>
      {/if}

      <textarea rows="3" placeholder="Add notes" aria-label="Notes" bind:value={notes}></textarea>

      {#if editing.event?.recurring}
        <div class="hint">Changes apply only to this occurrence.</div>
      {/if}
      {#if editing.event?.attendees.length}
        <div class="hint">Guests will be notified of changes.</div>
      {/if}
      {#if error}<div class="error-text">{error}</div>{/if}

      <div class="actions">
        <button type="button" class="push-button" disabled={busy} onclick={() => (store.popover = null)}>Cancel</button>
        <button type="submit" class="push-button primary" disabled={busy}>
          {#if busy}<span class="spinner"></span>{/if}{isNew ? "Add" : "Save"}
        </button>
      </div>
    </form>
  {/if}
</div>

<style>
  .backdrop {
    position: fixed;
    inset: 0;
    z-index: 20;
  }

  .card {
    position: fixed;
    z-index: 21;
    background: var(--bg-elevated);
    border-radius: 12px;
    box-shadow: var(--shadow-pop);
    padding: 14px;
    max-height: calc(100vh - 24px);
    overflow-y: auto;
    animation: pop-in 0.12s ease-out;
  }

  .title-row {
    display: flex;
    gap: 9px;
    align-items: baseline;
  }

  .color {
    width: 10px;
    height: 10px;
    border-radius: 3px;
    flex: none;
    transform: translateY(1px);
  }

  h3 {
    margin: 0;
    font-size: 15px;
    font-weight: 600;
    overflow-wrap: anywhere;
  }

  .when {
    margin: 5px 0 0 19px;
    color: var(--text-2);
    white-space: pre-line;
  }

  .join {
    width: 100%;
    margin-top: 11px;
    height: 28px;
  }

  .line {
    display: flex;
    gap: 7px;
    align-items: flex-start;
    margin-top: 9px;
    overflow-wrap: anywhere;
  }

  .line :global(svg) {
    flex: none;
    margin-top: 2px;
    color: var(--text-3);
  }

  .muted {
    color: var(--text-2);
    font-size: 12px;
  }

  .attendees {
    margin-top: 9px;
    padding: 7px 9px;
    border-radius: 7px;
    background: var(--bg-field);
    font-size: 12px;
    max-height: 130px;
    overflow-y: auto;
  }

  .attendee {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    padding: 1px 0;
  }

  .attendee-name {
    overflow: hidden;
    white-space: nowrap;
    text-overflow: ellipsis;
  }

  .attendee-status,
  .attendee-more {
    color: var(--text-3);
    flex: none;
  }

  .notes {
    margin-top: 10px;
    padding-top: 9px;
    border-top: 0.5px solid var(--line);
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    font-size: 12px;
    max-height: 190px;
    overflow-y: auto;
  }

  .link {
    display: inline;
    color: var(--accent);
    text-align: left;
    overflow-wrap: anywhere;
    cursor: pointer;
  }

  .link:hover {
    text-decoration: underline;
  }

  .calendar-name {
    margin-top: 10px;
  }

  .actions {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: 6px;
    margin-top: 12px;
  }

  .spread {
    margin-top: 8px;
  }

  .grow {
    flex: 1;
  }

  .confirm {
    margin-top: 12px;
    padding-top: 10px;
    border-top: 0.5px solid var(--line);
  }

  .confirm .actions {
    margin-top: 8px;
  }

  .editor {
    display: flex;
    flex-direction: column;
    gap: 7px;
  }

  .title-input {
    font-size: 15px;
    font-weight: 600;
    padding: 6px 8px;
  }

  .toggle {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 3px 0 1px;
  }

  .toggle input {
    position: absolute;
    opacity: 0;
    width: 0;
    height: 0;
    padding: 0;
  }

  .switch {
    position: relative;
    width: 28px;
    height: 17px;
    border-radius: 9px;
    background: var(--bg-active);
    transition: background 0.12s;
    flex: none;
  }

  .switch::after {
    content: "";
    position: absolute;
    left: 2px;
    top: 2px;
    width: 13px;
    height: 13px;
    border-radius: 50%;
    background: #fff;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.3);
    transition: transform 0.12s;
  }

  .toggle input:checked + .switch {
    background: var(--accent);
  }

  .toggle input:checked + .switch::after {
    transform: translateX(11px);
  }

  .toggle input:focus-visible + .switch {
    outline: 2px solid var(--accent);
    outline-offset: 1px;
  }

  .when-grid {
    display: grid;
    grid-template-columns: 46px minmax(0, 1fr) 96px;
    gap: 5px 6px;
    align-items: center;
  }

  .when-grid.all-day {
    grid-template-columns: 46px minmax(0, 1fr);
  }

  .field-label {
    color: var(--text-2);
    font-size: 12px;
  }

  .calendar-field {
    display: grid;
    grid-template-columns: 46px minmax(0, 1fr);
    gap: 6px;
    align-items: center;
    margin-top: 2px;
  }

  textarea {
    margin-top: 2px;
    min-height: 56px;
  }
</style>
