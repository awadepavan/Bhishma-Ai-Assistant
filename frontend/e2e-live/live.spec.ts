import { expect, test } from "@playwright/test"

/**
 * Live verification against a running FastAPI backend and a real provider key.
 *
 * Kept out of `e2e/` on purpose: the normal suites must never consume quota.
 * Run explicitly with `npm run test:live`, and only when both the backend and
 * the frontend are already running.
 *
 * Budget: five model requests in total (A: 1, B: 2, C: 2). Test D touches only
 * memory CRUD and costs nothing.
 */

// Streaming a real reply is slower than a mocked one.
test.setTimeout(120_000)
test.describe.configure({ mode: "serial" })

const UI_TEST_WORD = "sapphire"
const UI_TEST_PROJECT = "Bhishma"

async function ask(page: import("@playwright/test").Page, message: string) {
  await page.getByRole("textbox", { name: /message bhishma/i }).fill(message)
  await page.getByRole("button", { name: /send message/i }).click()
}

/**
 * The turn is finished once the composer offers Send again.
 *
 * Deliberately does not require the Stop button to be caught: a short reply
 * from a fast model can complete between two polls, and failing on that would
 * be testing the poll interval rather than the product.
 */
async function waitForReply(page: import("@playwright/test").Page) {
  await expect(page.locator(".bhishma-prose").last()).toBeVisible({ timeout: 60_000 })
  await expect(page.getByRole("button", { name: /send message/i })).toBeVisible({
    timeout: 90_000,
  })
}

/**
 * Samples the assistant's text while the turn runs.
 *
 * Seeing the same message at two different lengths is direct evidence that the
 * answer is rendered incrementally rather than appearing whole at the end.
 */
async function observeGrowth(page: import("@playwright/test").Page): Promise<number[]> {
  const lengths = new Set<number>()
  const deadline = Date.now() + 60_000

  while (Date.now() < deadline) {
    const text = await page
      .locator(".bhishma-prose")
      .last()
      .textContent()
      .catch(() => null)
    if (text) lengths.add(text.length)

    const finished = await page
      .getByRole("button", { name: /send message/i })
      .isVisible()
      .catch(() => false)
    if (finished && lengths.size > 0) break

    await page.waitForTimeout(60)
  }
  return [...lengths].sort((a, b) => a - b)
}

test("A: a new chat streams a reply visibly", async ({ page }) => {
  await page.goto("/chat")
  await expect(page.getByText("Your personal AI assistant.")).toBeVisible()

  await ask(page, "Reply with exactly: Bhishma web online")

  // Sampling while the turn runs shows the answer arriving in pieces.
  const lengths = await observeGrowth(page)
  await waitForReply(page)

  console.log(`  [live] observed assistant text lengths: ${lengths.join(" → ")}`)
  expect(lengths.length).toBeGreaterThan(1)

  // Scoped to the assistant's own response: the same words also appear in the
  // echoed question, the header title and the sidebar entry.
  await expect(page.locator(".bhishma-prose").last()).toContainText(/Bhishma web online/i)
  // The conversation was created lazily and the URL rewritten in place.
  await expect(page).toHaveURL(/\/chat\/[0-9a-f-]{36}$/)
})

test("B: memory within one conversation survives a second turn", async ({ page }) => {
  await page.goto("/chat")

  await ask(page, `My UI test word is ${UI_TEST_WORD}.`)
  await waitForReply(page)
  const url = page.url()

  await ask(page, "What is my UI test word?")
  await waitForReply(page)

  await expect(page.locator(".bhishma-prose").last()).toContainText(
    new RegExp(UI_TEST_WORD, "i")
  )
  // Both turns stayed in the same conversation.
  expect(page.url()).toBe(url)
})

test("C: long-term memory crosses conversations", async ({ page }) => {
  await page.goto("/chat")
  await ask(page, `Remember that my UI test project is ${UI_TEST_PROJECT}.`)
  await waitForReply(page)
  await expect(page.getByText(/Saved to memory|Memory updated/)).toBeVisible({
    timeout: 15_000,
  })

  // A brand new conversation, with no shared message history.
  await page.goto("/chat")
  await expect(page.getByText("Your personal AI assistant.")).toBeVisible()
  await ask(page, "What UI test project am I working on?")
  await waitForReply(page)

  await expect(page.locator(".bhishma-prose").last()).toContainText(
    new RegExp(UI_TEST_PROJECT, "i")
  )
})

test("D: memory management works with no model request", async ({ page }) => {
  const modelCalls: string[] = []
  page.on("request", (request) => {
    // Scoped to the backend's chat endpoints. The frontend's own /chat route
    // and its RSC prefetches are not model requests.
    if (/\/api\/v1\/chat(\/stream)?$/.test(new URL(request.url()).pathname)) {
      modelCalls.push(request.url())
    }
  })

  await page.goto("/memories")

  // The memory saved during test C is listed here.
  const saved = page.getByText(new RegExp(UI_TEST_PROJECT, "i")).first()
  await expect(saved).toBeVisible({ timeout: 15_000 })

  // Add one by hand.
  await page.getByRole("button", { name: /add memory/i }).click()
  const addDialog = page.getByRole("dialog")
  await addDialog.getByLabel("Category").selectOption("preference")
  await addDialog
    .getByLabel("Memory")
    .fill("I prefer short answers during UI verification.")
  await addDialog.getByRole("button", { name: "Add memory" }).click()
  await expect(
    page.getByText("I prefer short answers during UI verification.")
  ).toBeVisible()

  // Edit it.
  const row = page
    .locator("li")
    .filter({ hasText: "I prefer short answers during UI verification." })
  await row.getByRole("button", { name: "Memory actions" }).click()
  await page.getByRole("menuitem", { name: "Edit" }).click()
  const editDialog = page.getByRole("dialog")
  await editDialog.getByLabel("Memory").fill("I prefer very short answers.")
  await editDialog.getByRole("button", { name: "Save changes" }).click()
  await expect(page.getByText("I prefer very short answers.")).toBeVisible()

  // Delete it again, leaving the account as it was found.
  const edited = page.locator("li").filter({ hasText: "I prefer very short answers." })
  await edited.getByRole("button", { name: "Memory actions" }).click()
  await page.getByRole("menuitem", { name: "Forget" }).click()
  await page.getByRole("dialog").getByRole("button", { name: "Forget" }).click()
  // Asserted on the list row: the confirmation dialog quotes the memory too,
  // by design, so a bare text match would be ambiguous.
  await expect(edited).toBeHidden()

  // The whole page never touched the chat endpoints, so it cost no quota.
  expect(modelCalls).toEqual([])
})

test("E: profile round trip costs no model request", async ({ page }) => {
  const modelCalls: string[] = []
  page.on("request", (request) => {
    // Scoped to the backend's chat endpoints. The frontend's own /chat route
    // and its RSC prefetches are not model requests.
    if (/\/api\/v1\/chat(\/stream)?$/.test(new URL(request.url()).pathname)) {
      modelCalls.push(request.url())
    }
  })

  await page.goto("/profile")
  await page.getByRole("button", { name: "Edit profile" }).click()
  // Scoped by role: "Clear occupation" also matches a plain label lookup.
  await page.getByRole("textbox", { name: "Occupation" }).fill("UI verification")
  await page.getByRole("button", { name: "Save" }).click()
  await expect(page.getByText("UI verification")).toBeVisible()

  await page.getByRole("button", { name: "Edit profile" }).click()
  await page.getByRole("button", { name: "Clear occupation" }).click()
  await page.getByRole("button", { name: "Save" }).click()
  await expect(page.getByText("Not set").first()).toBeVisible()

  expect(modelCalls).toEqual([])
})
