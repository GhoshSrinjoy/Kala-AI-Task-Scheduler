<script lang="ts">
  import { onMount } from "svelte";
  import { isMac } from "../lib/platform";

  // macOS draws its own native traffic lights; these match them elsewhere.
  let {
    onclose,
    onminimize,
    onmaximize,
  }: { onclose: () => void; onminimize: () => void; onmaximize?: () => void } = $props();

  onMount(() => {
    const blur = () => document.body.classList.add("window-blurred");
    const focus = () => document.body.classList.remove("window-blurred");
    window.addEventListener("blur", blur);
    window.addEventListener("focus", focus);
    return () => {
      window.removeEventListener("blur", blur);
      window.removeEventListener("focus", focus);
    };
  });
</script>

{#if !isMac}
  <div class="lights">
    <button class="light close" aria-label="Close" onclick={onclose}>
      <svg viewBox="0 0 10 10"><path d="M2.5 2.5l5 5M7.5 2.5l-5 5" /></svg>
    </button>
    <button class="light minimize" aria-label="Minimize" onclick={onminimize}>
      <svg viewBox="0 0 10 10"><path d="M2 5h6" /></svg>
    </button>
    {#if onmaximize}
      <button class="light maximize" aria-label="Maximize" onclick={onmaximize}>
        <svg viewBox="0 0 10 10"><path d="M2.5 5h5M5 2.5v5" /></svg>
      </button>
    {/if}
  </div>
{/if}

<style>
  .lights {
    display: flex;
    gap: 8px;
    flex: none;
  }

  .light {
    width: 12px;
    height: 12px;
    border-radius: 50%;
    box-shadow: inset 0 0 0 0.5px rgba(0, 0, 0, 0.12);
    display: grid;
    place-items: center;
  }

  .light svg {
    width: 10px;
    height: 10px;
    stroke: rgba(0, 0, 0, 0.55);
    stroke-width: 1.3;
    stroke-linecap: round;
    fill: none;
    opacity: 0;
  }

  .lights:hover svg {
    opacity: 1;
  }

  .close {
    background: #ff5f57;
  }

  .minimize {
    background: #febc2e;
  }

  .maximize {
    background: #28c840;
  }

  :global(body.window-blurred) .light {
    background: var(--line-strong);
  }
</style>
