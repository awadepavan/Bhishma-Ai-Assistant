import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import { MemoriesView } from "./memories-view"
import {
  jsonResponse,
  makeMemory,
  mockFetchRoutes,
  page,
} from "@/test-utils"

const MEMORIES = [
  makeMemory({
    id: "m-pref",
    category: "preference",
    content: "Prefers practical programming examples.",
  }),
  makeMemory({
    id: "m-project",
    category: "project",
    content: "Building a personal AI assistant called Bhishma.",
    source: "automatic_extraction",
  }),
  makeMemory({ id: "m-learn", category: "learning", content: "Learning FastAPI." }),
]

/** The memories page does not need the conversation context. */
function renderMemories() {
  return render(<MemoriesView />)
}

describe("MemoriesView", () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it("lists memories grouped by category", async () => {
    mockFetchRoutes({ "GET /memories": () => jsonResponse(page(MEMORIES)) })
    renderMemories()

    expect(
      await screen.findByText("Prefers practical programming examples.")
    ).toBeInTheDocument()

    // Human labels, not the API's snake_case enum values.
    expect(screen.getByRole("heading", { name: "Preferences" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Projects" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Learning" })).toBeInTheDocument()
  })

  it("hides internal scoring and provenance fields", async () => {
    mockFetchRoutes({ "GET /memories": () => jsonResponse(page(MEMORIES)) })
    const { container } = renderMemories()
    await screen.findByText("Learning FastAPI.")

    // These exist in the API response but are not a user-facing concept.
    const text = container.textContent ?? ""
    expect(text).not.toContain("0.95")
    expect(text).not.toContain("importance")
    expect(text).not.toContain("normalized")
    expect(text).not.toContain("m-pref")
  })

  it("teaches the feature when there is nothing saved yet", async () => {
    mockFetchRoutes({ "GET /memories": () => jsonResponse(page([])) })
    renderMemories()

    expect(
      await screen.findByText("Bhishma doesn't have any saved memories yet.")
    ).toBeInTheDocument()
    expect(
      screen.getByText(/Remember that I prefer practical examples/)
    ).toBeInTheDocument()
  })

  it("searches through the backend, debounced rather than per keystroke", async () => {
    const fetchMock = mockFetchRoutes({
      "GET /memories": (url) =>
        jsonResponse(
          url.includes("query=") ? page([MEMORIES[1]]) : page(MEMORIES)
        ),
    })
    renderMemories()
    const user = userEvent.setup()

    await screen.findByText("Learning FastAPI.")
    const initialCalls = fetchMock.mock.calls.length

    await user.type(screen.getByLabelText("Search memories"), "bhishma")

    await waitFor(() =>
      expect(
        screen.queryByText("Prefers practical programming examples.")
      ).not.toBeInTheDocument()
    )
    expect(
      screen.getByText("Building a personal AI assistant called Bhishma.")
    ).toBeInTheDocument()

    // Seven characters typed must not mean seven requests.
    expect(fetchMock.mock.calls.length - initialCalls).toBeLessThan(7)
    expect(String(fetchMock.mock.calls.at(-1)![0])).toContain("query=bhishma")
  })

  it("shows a distinct empty state when a search matches nothing", async () => {
    mockFetchRoutes({
      "GET /memories": (url) =>
        jsonResponse(url.includes("query=") ? page([]) : page(MEMORIES)),
    })
    renderMemories()
    const user = userEvent.setup()

    await screen.findByText("Learning FastAPI.")
    await user.type(screen.getByLabelText("Search memories"), "nothing")

    expect(await screen.findByText("No memories match that search.")).toBeInTheDocument()
  })

  it("filters by category through the API", async () => {
    const fetchMock = mockFetchRoutes({
      "GET /memories": (url) =>
        jsonResponse(url.includes("category=project") ? page([MEMORIES[1]]) : page(MEMORIES)),
    })
    renderMemories()
    const user = userEvent.setup()

    await screen.findByText("Learning FastAPI.")
    await user.click(screen.getByRole("button", { name: "Projects", pressed: false }))

    await waitFor(() =>
      expect(screen.queryByText("Learning FastAPI.")).not.toBeInTheDocument()
    )
    expect(String(fetchMock.mock.calls.at(-1)![0])).toContain("category=project")
  })

  it("adds a memory exactly as typed, with no client-side rewriting", async () => {
    const fetchMock = mockFetchRoutes({
      "GET /memories": () => jsonResponse(page(MEMORIES)),
      "POST /memories": () =>
        jsonResponse({ memory: makeMemory({ id: "m-new" }), action: "add" }, 201),
    })
    renderMemories()
    const user = userEvent.setup()

    await screen.findByText("Learning FastAPI.")
    await user.click(screen.getByRole("button", { name: /add memory/i }))

    const dialog = await screen.findByRole("dialog")
    await user.type(
      within(dialog).getByLabelText("Memory"),
      "I prefer simple English explanations."
    )
    await user.selectOptions(within(dialog).getByLabelText("Category"), "preference")
    await user.click(within(dialog).getByRole("button", { name: "Add memory" }))

    await waitFor(() => {
      const post = fetchMock.mock.calls.find(
        ([, init]) => (init as RequestInit)?.method === "POST"
      )
      expect(JSON.parse((post![1] as RequestInit).body as string)).toEqual({
        content: "I prefer simple English explanations.",
        category: "preference",
      })
    })
  })

  it("edits a memory in place through PATCH", async () => {
    const fetchMock = mockFetchRoutes({
      "GET /memories": () => jsonResponse(page(MEMORIES)),
      "PATCH /memories/m-learn": () =>
        jsonResponse(makeMemory({ id: "m-learn", content: "Learning FastAPI and SQLAlchemy." })),
    })
    renderMemories()
    const user = userEvent.setup()

    await screen.findByText("Learning FastAPI.")
    const row = screen.getByText("Learning FastAPI.").closest("li")!
    await user.click(within(row).getByRole("button", { name: "Memory actions" }))
    await user.click(await screen.findByRole("menuitem", { name: "Edit wording" }))

    const dialog = await screen.findByRole("dialog")
    const field = within(dialog).getByLabelText("Memory")
    // The dialog is pre-filled with the existing wording.
    expect(field).toHaveValue("Learning FastAPI.")

    await user.clear(field)
    await user.type(field, "Learning FastAPI and SQLAlchemy.")
    await user.click(within(dialog).getByRole("button", { name: "Save changes" }))

    await waitFor(() => {
      const patch = fetchMock.mock.calls.find(
        ([, init]) => (init as RequestInit)?.method === "PATCH"
      )
      expect(JSON.parse((patch![1] as RequestInit).body as string).content).toBe(
        "Learning FastAPI and SQLAlchemy."
      )
    })
  })

  it("confirms before forgetting a memory, then removes it", async () => {
    mockFetchRoutes({
      "GET /memories": () => jsonResponse(page(MEMORIES)),
      "DELETE /memories/m-learn": () => new Response(null, { status: 204 }),
    })
    renderMemories()
    const user = userEvent.setup()

    await screen.findByText("Learning FastAPI.")
    const row = screen.getByText("Learning FastAPI.").closest("li")!
    await user.click(within(row).getByRole("button", { name: "Memory actions" }))
    await user.click(await screen.findByRole("menuitem", { name: "Forget" }))

    const dialog = await screen.findByRole("dialog")
    expect(dialog).toHaveTextContent(
      "Bhishma will no longer use it in future conversations."
    )

    await user.click(within(dialog).getByRole("button", { name: "Forget" }))

    await waitFor(() =>
      expect(screen.queryByText("Learning FastAPI.")).not.toBeInTheDocument()
    )
    expect(screen.getByText("Prefers practical programming examples.")).toBeInTheDocument()
  })

  it("offers a retry when the backend is unreachable", async () => {
    let attempt = 0
    mockFetchRoutes({
      "GET /memories": () => {
        attempt += 1
        if (attempt === 1) throw new TypeError("Failed to fetch")
        return jsonResponse(page(MEMORIES))
      },
    })
    renderMemories()
    const user = userEvent.setup()

    expect(await screen.findByText("Can't connect to Bhishma's server.")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Retry" }))

    expect(await screen.findByText("Learning FastAPI.")).toBeInTheDocument()
  })
})
