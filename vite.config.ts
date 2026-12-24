import { defineConfig } from "vite";
import { svelte } from "@sveltejs/vite-plugin-svelte";

export default defineConfig({
  plugins: [svelte()],
  clearScreen: false,
  server: { port: 1420, strictPort: true },
  build: {
    target: ["es2021", "chrome105", "safari15"],
    cssCodeSplit: true,
    rollupOptions: { input: { main: "index.html", chat: "chat.html" } },
  },
});
