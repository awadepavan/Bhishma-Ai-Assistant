import { expect, test } from "@playwright/test"

/**
 * Live verification of the Phase 8 memory UI, against a running backend.
 *
 * Deliberately avoids the chat endpoint: everything here is memory management,
 * which costs **no chat request**. The only provider traffic is the embedding
 * requests the backend makes when a memory is written, and the test asserts
 * that no chat request happens at all.
 */

test.setTimeout(120_000)
test.describe.configure({ mode: "serial" })

// Distinct wording rather than a numbered variant of one sentence: the
// database is real and persists, and two fixtures differing only by an id are
// near-identical to the deduplicator, which will correctly merge them.
const CAREER_FACT = "Temporary verification fact about piloting airships."
const CORRECTED = "Temporary verification fact about restoring pipe organs."

/** Fails the test if the page ever asks the backend to run a model turn. */
function forbidChatRequests(page: import("@playwright/test").Page): string[] {
  const chatCalls: string[] = []
  page.on("request", (request) => {
    if (/\/api\/v1\/chat(\/stream)?$/.test(new URL(request.url()).pathname)) {
      chatCalls.push(request.url())
    }
  })
  return chatCalls
}

test("B: semantic search finds a memory that shares no wording", async ({ page }) => {
  const chatCalls = forbidChatRequests(page)
  await page.goto("/memories")

  await expect(page.getByRole("tab", { name: "Active" })).toBeVisible()

  await page.getByLabel("Search memories").fill("practical learning")

  // "hands-on exercises" shares no content word with "practical learning";
  // finding it is the point of this phase.
  await expect(
    page.getByText(/hands-on exercises/i).first()
  ).toBeVisible({ timeout: 20_000 })

  expect(chatCalls).toEqual([])
})

test("D: correcting a fact keeps the old version as history", async ({ page }) => {
  const chatCalls = forbidChatRequests(page)
  await page.goto("/memories")

  // Add the fact this test will correct.
  await page.getByRole("button", { name: /add memory/i }).click()
  const addDialog = page.getByRole("dialog")
  await addDialog.getByLabel("Category").selectOption("career")
  await addDialog.getByLabel("Memory").fill(CAREER_FACT)
  await addDialog.getByRole("button", { name: "Add memory" }).click()
  await expect(page.getByText(CAREER_FACT)).toBeVisible({ timeout: 20_000 })

  // Correct it.
  const row = page.locator("li").filter({ hasText: CAREER_FACT })
  await row.getByRole("button", { name: "Memory actions" }).click()
  await page.getByRole("menuitem", { name: "Correct information" }).click()

  const correctDialog = page.getByRole("dialog")
  await expect(correctDialog.getByText(CAREER_FACT)).toBeVisible()
  await correctDialog.getByLabel("Correct information").fill(CORRECTED)
  await correctDialog.getByRole("button", { name: "Save correction" }).click()

  // Active now shows the new fact and not the old one. Scoped to the list:
  // the closing dialog still quotes the old wording for a moment.
  await expect(
    page.locator("li").filter({ hasText: CORRECTED })
  ).toBeVisible({ timeout: 20_000 })
  await expect(page.locator("li").filter({ hasText: CAREER_FACT })).toBeHidden()

  // The old fact is in Replaced, with what replaced it.
  await page.getByRole("tab", { name: "Replaced" }).click()
  await expect(page.getByText(CAREER_FACT)).toBeVisible({ timeout: 20_000 })
  const historyRow = page.locator("li").filter({ hasText: CAREER_FACT })
  await expect(historyRow).toContainText("Replaced by")
  await expect(historyRow).toContainText(CORRECTED)

  expect(chatCalls).toEqual([])
})

test("cleanup: remove the verification fixtures", async ({ request }) => {
  // The live database is the real one. A verification run must not leave its
  // own fixtures behind for the user to find later.
  for (const status of ["active", "superseded", "inactive", "archived"]) {
    const response = await request.get(
      `http://127.0.0.1:8000/api/v1/memories?status=${status}&limit=200`
    )
    const body = await response.json()
    for (const item of body.items ?? []) {
      if (String(item.content).startsWith("Temporary verification fact")) {
        await request.delete(
          `http://127.0.0.1:8000/api/v1/memories/${item.id}?permanent=true`
        )
      }
    }
  }
})

test("the three status views are reachable and distinct", async ({ page }) => {
  await page.goto("/memories")

  for (const name of ["Active", "Replaced", "Archived"]) {
    await page.getByRole("tab", { name }).click()
    await expect(page.getByRole("tab", { name })).toHaveAttribute(
      "aria-selected",
      "true"
    )
  }

  // Implementation vocabulary stays out of the product surface.
  const body = (await page.locator("body").textContent()) ?? ""
  for (const word of ["embedding", "vector", "cosine", "superseded"]) {
    expect(body.toLowerCase()).not.toContain(word)
  }
})
