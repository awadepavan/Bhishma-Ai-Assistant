import { expect, test, type Page, type Route } from "@playwright/test"

/**
 * Browser end-to-end coverage, run against a mocked backend.
 *
 * These exercise the real Next.js app in a real browser — routing, hydration,
 * streaming through `fetch`, the drawer, dialogs — while every API response is
 * intercepted. **No Gemini quota is consumed by this suite.** The live checks
 * against the real backend are a separate, deliberately tiny script.
 */

const API = "**/api/v1"

const CONVERSATION_ID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

function sse(frames: Array<[string, unknown]>): string {
  return frames
    .map(([event, data]) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)
    .join("")
}

const conversation = {
  id: CONVERSATION_ID,
  title: "Bhishma web online",
  created_at: new Date().toISOString(),
  updated_at: new Date().toISOString(),
  archived: false,
  message_count: 2,
}

const memory = {
  id: "mem-1",
  category: "project",
  content: "Building a personal AI assistant called Bhishma.",
  importance: 0.7,
  confidence: 0.95,
  source: "explicit_user",
  status: "active",
  created_at: new Date().toISOString(),
  updated_at: new Date().toISOString(),
}

/** Installs a complete mock backend for one test. */
async function mockBackend(
  page: Page,
  options: { conversations?: unknown[]; streamFrames?: Array<[string, unknown]> } = {}
) {
  const conversations = options.conversations ?? []

  await page.route(`${API}/conversations*`, async (route: Route) => {
    if (route.request().method() !== "GET") return route.fallback()
    await route.fulfill({
      json: {
        items: conversations,
        total: conversations.length,
        limit: 20,
        offset: 0,
      },
    })
  })

  await page.route(`${API}/conversations/*`, async (route: Route) => {
    const method = route.request().method()
    if (method === "DELETE") return route.fulfill({ status: 204, body: "" })
    if (method === "PATCH") {
      return route.fulfill({ json: { ...conversation, title: "Renamed by test" } })
    }
    await route.fulfill({
      json: {
        ...conversation,
        messages: [
          { id: "m1", role: "user", content: "Earlier question", created_at: "" },
          { id: "m2", role: "assistant", content: "Earlier answer", created_at: "" },
        ],
      },
    })
  })

  await page.route(`${API}/memories*`, async (route: Route) => {
    if (route.request().method() !== "GET") return route.fallback()
    await route.fulfill({ json: { items: [memory], total: 1, limit: 100, offset: 0 } })
  })

  await page.route(`${API}/profile`, async (route: Route) =>
    route.fulfill({
      json: { display_name: "Test User", occupation: "Engineer", location: "Pune" },
    })
  )

  await page.route(`${API}/health`, async (route: Route) =>
    route.fulfill({ json: { status: "ok", version: "1.0.0" } })
  )

  if (options.streamFrames) {
    await page.route(`${API}/chat/stream`, async (route: Route) =>
      route.fulfill({
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
        body: sse(options.streamFrames!),
      })
    )
  }
}

test.describe("chat", () => {
  test("streams a reply into a single assistant message", async ({ page }) => {
    await mockBackend(page, {
      streamFrames: [
        ["conversation", { conversation_id: CONVERSATION_ID, title: null }],
        ["delta", { text: "Bhishma " }],
        ["delta", { text: "web " }],
        ["delta", { text: "online" }],
        ["done", { message_id: "msg-1", conversation_id: CONVERSATION_ID }],
      ],
    })

    await page.goto("/chat")
    await expect(page.getByText("Your personal AI assistant.")).toBeVisible()

    await page.getByRole("textbox", { name: /message bhishma/i }).fill("Say hello")
    await page.getByRole("button", { name: /send message/i }).click()

    await expect(page.getByText("Bhishma web online")).toBeVisible()
    // The URL is rewritten in place once the conversation exists.
    await expect(page).toHaveURL(`/chat/${CONVERSATION_ID}`)
  })

  test("renders markdown and code with a working copy button", async ({ page }) => {
    await mockBackend(page, {
      streamFrames: [
        ["conversation", { conversation_id: CONVERSATION_ID, title: null }],
        [
          "delta",
          { text: "## Heading\n\n```python\ndef hello():\n    print(1)\n```\n" },
        ],
        ["done", { message_id: "msg-1", conversation_id: CONVERSATION_ID }],
      ],
    })

    await page.goto("/chat")
    await page.getByRole("textbox", { name: /message bhishma/i }).fill("Show code")
    await page.getByRole("button", { name: /send message/i }).click()

    await expect(page.getByRole("heading", { name: "Heading" })).toBeVisible()
    await expect(page.getByText("Python", { exact: true })).toBeVisible()

    await page.getByRole("button", { name: /copy code/i }).click()
    const clipboard = await page.evaluate(() => navigator.clipboard.readText())
    // Chromium on Windows normalises newlines to CRLF on a clipboard round
    // trip, so compare on line content rather than on the platform's encoding.
    expect(clipboard.replace(/\r\n/g, "\n")).toBe("def hello():\n    print(1)")
  })

  test("reloads history from the API on a direct visit", async ({ page }) => {
    await mockBackend(page, { conversations: [conversation] })

    // No prior client state at all: this is a cold page load.
    await page.goto(`/chat/${CONVERSATION_ID}`)

    await expect(page.getByText("Earlier question")).toBeVisible()
    await expect(page.getByText("Earlier answer")).toBeVisible()
    await expect(page).toHaveTitle(/Bhishma web online — Bhishma/)
  })

  test("shows a way forward for an unknown conversation", async ({ page }) => {
    await mockBackend(page)
    await page.route(`${API}/conversations/*`, async (route: Route) =>
      route.fulfill({
        status: 404,
        json: {
          error: {
            code: "conversation_not_found",
            message: "That conversation no longer exists.",
            details: null,
          },
        },
      })
    )

    await page.goto("/chat/00000000-0000-0000-0000-000000000000")

    await expect(page.getByText("This conversation could not be found.")).toBeVisible()
    await expect(page.getByRole("link", { name: "Start a new chat" })).toBeVisible()
  })

  test("shows a friendly quota message rather than a status code", async ({ page }) => {
    await mockBackend(page, {
      streamFrames: [
        ["conversation", { conversation_id: CONVERSATION_ID, title: null }],
        [
          "error",
          {
            code: "provider_quota_exceeded",
            message: "Bhishma has reached the current usage limit.",
          },
        ],
      ],
    })

    await page.goto("/chat")
    await page.getByRole("textbox", { name: /message bhishma/i }).fill("Hello")
    await page.getByRole("button", { name: /send message/i }).click()

    // Next renders its own route-announcer with role="alert", so scope to the
    // one this test is about.
    const alert = page.getByRole("alert").filter({ hasText: "usage limit" })
    await expect(alert).toContainText("Bhishma has reached the current usage limit.")
    await expect(alert).toContainText("Retrying now won't help.")
    // The raw transport failure never surfaces.
    await expect(alert).not.toContainText("500")
  })
})

test.describe("navigation", () => {
  test("shows the conversation in the sidebar and opens it", async ({ page }) => {
    await mockBackend(page, { conversations: [conversation] })
    await page.goto("/chat")

    const link = page.getByRole("link", { name: "Bhishma web online" })
    await expect(link).toBeVisible()
    await link.click()

    await expect(page).toHaveURL(`/chat/${CONVERSATION_ID}`)
    await expect(page.getByText("Earlier answer")).toBeVisible()
  })

  test("reaches memories, profile and settings directly", async ({ page }) => {
    await mockBackend(page, { conversations: [conversation] })

    await page.goto("/memories")
    await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible()
    await expect(
      page.getByText("Building a personal AI assistant called Bhishma.")
    ).toBeVisible()

    await page.goto("/profile")
    await expect(page.getByText("Test User")).toBeVisible()
    await expect(page.getByText("Profile and memory are different things")).toBeVisible()

    await page.goto("/settings")
    await expect(page.getByText("Connected")).toBeVisible()
    // Provider internals stay out of the product surface.
    await expect(page.locator("body")).not.toContainText("gemini")
  })

  test("shows a branded 404 for an unknown route", async ({ page }) => {
    await mockBackend(page)
    await page.goto("/does-not-exist")

    await expect(page.getByText("This page doesn't exist.")).toBeVisible()
    await expect(page.getByRole("link", { name: "Back to Bhishma" })).toBeVisible()
  })
})

test.describe("responsive layout", () => {
  const WIDTHS = [375, 390, 430, 768, 1280, 1440, 1920]

  for (const width of WIDTHS) {
    test(`has no horizontal page overflow at ${width}px`, async ({ page }) => {
      await mockBackend(page, {
        conversations: [conversation],
        streamFrames: [
          ["conversation", { conversation_id: CONVERSATION_ID, title: null }],
          [
            "delta",
            {
              text:
                "| Column one | Column two | Column three | Column four |\n" +
                "| --- | --- | --- | --- |\n" +
                "| aaaaaaaaaaaa | bbbbbbbbbbbb | cccccccccccc | dddddddddddd |\n\n" +
                "```python\n" +
                "def a_very_long_function_name(argument_one, argument_two, argument_three, argument_four):\n" +
                "    return argument_one\n" +
                "```\n\n" +
                "Averyveryverylongunbrokenwordthatshouldnotwidenthepagelayoutatallevenonasmallphone.",
            },
          ],
          ["done", { message_id: "msg-1", conversation_id: CONVERSATION_ID }],
        ],
      })

      await page.setViewportSize({ width, height: 800 })
      await page.goto("/chat")
      await page.getByRole("textbox", { name: /message bhishma/i }).fill("Wide content")
      await page.getByRole("button", { name: /send message/i }).click()
      await expect(page.getByRole("table")).toBeVisible()

      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth
      )
      // Wide content scrolls inside its own container; the page never does.
      expect(overflow).toBeLessThanOrEqual(1)
    })
  }

  test("uses a drawer on mobile and closes it after choosing a conversation", async ({
    page,
  }) => {
    await mockBackend(page, { conversations: [conversation] })
    await page.setViewportSize({ width: 390, height: 844 })
    await page.goto("/chat")

    // The persistent sidebar is hidden; the conversation is not reachable yet.
    await expect(page.getByRole("link", { name: "Bhishma web online" })).toBeHidden()

    await page.getByRole("button", { name: "Open navigation" }).click()
    const link = page.getByRole("link", { name: "Bhishma web online" })
    await expect(link).toBeVisible()

    await link.click()
    await expect(page).toHaveURL(`/chat/${CONVERSATION_ID}`)
    await expect(link).toBeHidden()
  })

  test("keeps a readable line length on a wide desktop", async ({ page }) => {
    await mockBackend(page, {
      streamFrames: [
        ["conversation", { conversation_id: CONVERSATION_ID, title: null }],
        ["delta", { text: "word ".repeat(400) }],
        ["done", { message_id: "msg-1", conversation_id: CONVERSATION_ID }],
      ],
    })

    await page.setViewportSize({ width: 1920, height: 1080 })
    await page.goto("/chat")
    await page.getByRole("textbox", { name: /message bhishma/i }).fill("Long answer")
    await page.getByRole("button", { name: /send message/i }).click()

    const prose = page.locator(".bhishma-prose").first()
    await expect(prose).toBeVisible()
    const box = await prose.boundingBox()
    // A full-width paragraph on a 1920px display is unreadable.
    expect(box!.width).toBeLessThan(800)
  })
})

test.describe("theme", () => {
  test("switches and persists the choice", async ({ page }) => {
    await mockBackend(page)
    await page.goto("/settings")

    await page.getByRole("radio", { name: "Dark" }).click()
    await expect(page.locator("html")).toHaveClass(/dark/)

    await page.reload()
    // Persisted locally, so the choice survives a reload.
    await expect(page.locator("html")).toHaveClass(/dark/)

    await page.getByRole("radio", { name: "Light" }).click()
    await expect(page.locator("html")).not.toHaveClass(/dark/)
  })
})

test.describe("accessibility", () => {
  test("supports keyboard navigation and labels icon-only actions", async ({ page }) => {
    await mockBackend(page, { conversations: [conversation] })
    await page.goto("/chat")

    // Every icon-only control carries an accessible name. The menu button is
    // display:none on desktop and so is absent from the accessibility tree;
    // it is checked at a mobile width where it is actually offered.
    await expect(page.getByRole("button", { name: "Send message" })).toBeAttached()
    await expect(
      page.getByRole("button", { name: "Actions for Bhishma web online" })
    ).toBeAttached()

    await page.setViewportSize({ width: 390, height: 844 })
    await expect(page.getByRole("button", { name: "Open navigation" })).toBeVisible()
    await page.setViewportSize({ width: 1280, height: 800 })

    // The composer is reachable and usable from the keyboard alone.
    await page.getByRole("textbox", { name: /message bhishma/i }).focus()
    await page.keyboard.type("typed with the keyboard")
    await expect(page.getByRole("textbox", { name: /message bhishma/i })).toHaveValue(
      "typed with the keyboard"
    )
  })

  test("gives dialogs an accessible name and closes them with Escape", async ({ page }) => {
    await mockBackend(page, { conversations: [conversation] })
    await page.goto("/chat")

    await page.getByRole("button", { name: "Actions for Bhishma web online" }).click()
    await page.getByRole("menuitem", { name: "Rename" }).click()

    const dialog = page.getByRole("dialog")
    await expect(dialog).toBeVisible()
    await expect(dialog.getByText("Rename conversation")).toBeVisible()

    await page.keyboard.press("Escape")
    await expect(dialog).toBeHidden()
  })
})
