import { defineConfig, devices } from "@playwright/test";

const runtime = globalThis as typeof globalThis & {
  process?: { env?: Record<string, string | undefined> };
};
const chromiumExecutablePath =
  runtime.process?.env?.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [
    ["list"],
    ["html", { outputFolder: "playwright-report", open: "never" }],
  ],
  use: {
    baseURL: "http://127.0.0.1:5173",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    {
      name: "chromium",
      use: {
        ...devices["Desktop Chrome"],
        launchOptions: chromiumExecutablePath
          ? { executablePath: chromiumExecutablePath }
          : undefined,
      },
    },
  ],
  webServer: [
    {
      command:
        "..\\backend\\.venv\\Scripts\\python -m uvicorn genomehmm.api.app:app --host 127.0.0.1 --port 8765",
      url: "http://127.0.0.1:8765/api/health",
      reuseExistingServer: true,
      timeout: 30_000,
    },
    {
      command: `set "GENOMEHMM_API_TARGET=http://127.0.0.1:8765" && npm run dev -- --host 127.0.0.1 --port 5173`,
      url: "http://127.0.0.1:5173",
      reuseExistingServer: true,
      timeout: 30_000,
    },
  ],
});
