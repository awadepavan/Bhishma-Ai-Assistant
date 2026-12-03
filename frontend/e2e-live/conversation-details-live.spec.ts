import { expect, test } from "@playwright/test"

/**
 * Live verification of the Phase 9 conversation-details dialog, against a
 * running backend holding a real summarised conversation.
 *
 * Costs nothing: the details endpoint reads stored rows, and the test asserts
 * that opening it never triggers a chat or summarisation request.
 */

test.setTimeout(120_000)

const CONVERSATION_TITLE = "Phase 9 UI verification"

/** Fails the test if the page ever asks the backend to run a model turn. */
function forbidChatRequests(page: import("@playwright/test").Page): string[] {
  const calls: string[] = []
  page.on("request", (request) => {
    if (/\/api\/v1\/chat(\/stream)?$/.test(new URL(request.url()).pathname)) {
      calls.push(request.url())
    }
  })
  return calls
}

test("conversation details show what Bhishma carries forward", async ({ page }) => {
  const chatCalls = forbidChatRequests(page)
  await page.goto("/chat")

  const row = page.locator("li").filter({ hasText: CONVERSATION_TITLE })
  await expect(row).toBeVisible({ timeout: 20_000 })

  await row.getByRole("button", { name: /actions for/i }).click()
  await page.getByRole("menuitem", { name: "Details" }).click()

  const dialog = page.getByRole("dialog")
  await expect(dialog).toContainText("Conversation details", { timeout: 20_000 })

  // The decision that was made, and the one that was ruled out, shown apart.
  await expect(dialog).toContainText("Decided")
  await expect(dialog).toContainText(/SSE/i)

  // Identifiers survive verbatim; a paraphrased one would be worthless.
  await expect(dialog).toContainText("/api/v1/chat/stream")
  await expect(dialog).toContainText("35658")

  // The constraint and the open question both made it through.
  await expect(dialog).toContainText(/Windows/i)
  await expect(dialog).toContainText(/auth provider/i)

  // And the promise the whole design rests on.
  await expect(dialog).toContainText(/Nothing has been deleted/i)

  expect(chatCalls).toEqual([])
})

test("the details dialog uses product language, not machinery", async ({ page }) => {
  await page.goto("/chat")

  const row = page.locator("li").filter({ hasText: CONVERSATION_TITLE })
  await row.getByRole("button", { name: /actions for/i }).click()
  await page.getByRole("menuitem", { name: "Details" }).click()
  await expect(page.getByRole("dialog")).toContainText("Conversation details")

  const body = (await page.locator("body").textContent()) ?? ""
  for (const word of ["gemini", "token", "checkpoint", "embedding", "sequence"]) {
    expect(body.toLowerCase()).not.toContain(word)
  }
})

test("the chat timeline still shows every message", async ({ page }) => {
  // The summary is model-context infrastructure. It must never replace what
  // the user can actually see.
  await page.goto("/chat")

  const row = page.locator("li").filter({ hasText: CONVERSATION_TITLE })
  await row.getByRole("link", { name: CONVERSATION_TITLE }).click()

  await expect(
    page.getByText("We're building the streaming endpoint for Project Orion.")
  ).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText(/Routine question 29 about deployment/)).toBeVisible()
})

test("Escape closes the dialog", async ({ page }) => {
  await page.goto("/chat")

  const row = page.locator("li").filter({ hasText: CONVERSATION_TITLE })
  await row.getByRole("button", { name: /actions for/i }).click()
  await page.getByRole("menuitem", { name: "Details" }).click()
  await expect(page.getByRole("dialog")).toBeVisible()

  await page.keyboard.press("Escape")
  await expect(page.getByRole("dialog")).toBeHidden()
})
