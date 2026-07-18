import react from "@vitejs/plugin-react";
import { configDefaults, defineConfig } from "vitest/config";

const runtime = globalThis as typeof globalThis & {
  process?: { env?: Record<string, string | undefined> };
};
const backendTarget =
  runtime.process?.env?.GENOMEHMM_API_TARGET ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": backendTarget,
    },
  },
  test: {
    environment: "jsdom",
    exclude: [...configDefaults.exclude, "e2e/**"],
    pool: "threads",
    setupFiles: ["./src/test/setup.ts"],
  },
});
