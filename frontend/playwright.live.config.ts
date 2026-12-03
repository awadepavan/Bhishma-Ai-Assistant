import { defineConfig, devices } from "@playwright/test"

/**
 * Live verification config.
 *
 * Separate from `playwright.config.ts` so the normal suite can never be run
 * against the real provider by accident. This one assumes the FastAPI backend
 * and the frontend are already running, and it consumes real quota.
 */
export default defineConfig({
  testDir: "./e2e-live",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [["list"]],
  use: {
    baseURL: process.env.BHISHMA_WEB_URL ?? "http://127.0.0.1:3000",
    permissions: ["clipboard-read", "clipboard-write"],
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
})
