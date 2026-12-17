import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

declare const process: { env: Record<string, string | undefined> };

// The dashboard talks only to the documented /v1 API, proxied so no CORS is opened. An API token
// is added here, by the dev server: it never reaches the browser.
const token = process.env.BLACKBOX_API_TOKEN;

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    proxy: {
      "/v1": {
        target: "http://127.0.0.1:8000",
        headers: token ? { Authorization: `Bearer ${token}` } : {},
      },
    },
  },
});
