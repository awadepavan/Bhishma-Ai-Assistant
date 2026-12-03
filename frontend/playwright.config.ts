import { defineConfig, devices } from "@playwright/test"

/**
 * Browser tests run against a production build with every API call
 * intercepted, so the suite consumes no Gemini quota and needs no backend.
 */
export default defineConfig({
  testDir: "./e2e",
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? "github" : [["list"]],
  use: {
    baseURL: "http://127.0.0.1:3100",
    trace: "on-first-retry",
    // The code-block copy button writes to the clipboard.
    permissions: ["clipboard-read", "clipboard-write"],
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: {
    command: "npm run build && npm run start -- --port 3100",
    url: "http://127.0.0.1:3100/chat",
    reuseExistingServer: !process.env.CI,
    timeout: 180_000,
  },
})
