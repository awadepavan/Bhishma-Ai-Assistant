import { screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ConversationDetailsDialog } from "./conversation-details"
import { Sidebar } from "./sidebar"
import {
  errorResponse,
  jsonResponse,
  makeConversation,
  mockFetchRoutes,
  page,
  renderWithProviders,
} from "@/test-utils"
import type { ConversationContext } from "@/types/api"

const CONVERSATION = makeConversation({ id: "c-1", title: "Streaming work" })

function context(overrides: Partial<ConversationContext> = {}): ConversationContext {
  return {
    conversation_id: "c-1",
    summary: {
      overview: "Working through the streaming endpoint.",
      current_goal: "Finish the SSE contract.",
      decisions: [
        { subject: "POST plus SSE", state: "decided" },
        { subject: "WebSockets", state: "rejected" },
        { subject: "Redis for caching", state: "considered" },
      ],
      constraints: ["Production target is Windows."],
      important_facts: ["The endpoint is /api/v1/chat/stream."],
      unresolved_items: ["Decide the auth provider."],
      covered_through_message: 84,
      revision: 3,
    },
    facts: ["The property ID is 35658."],
    message_count: 120,
    summarised_message_count: 84,
    ...overrides,
  }
}

describe("ConversationDetailsDialog", () => {
  afterEach(() => vi.unstubAllGlobals())

  it("shows the goal, summary, decisions and open items", async () => {
    mockFetchRoutes({
      "GET /conversations/c-1/context": () => jsonResponse(context()),
    })
    renderWithProviders(
      <ConversationDetailsDialog conversation={CONVERSATION} onClose={vi.fn()} />
    )

    expect(await screen.findByText("Finish the SSE contract.")).toBeInTheDocument()
    expect(screen.getByText("Working through the streaming endpoint.")).toBeInTheDocument()
    expect(screen.getByText("POST plus SSE")).toBeInTheDocument()
    expect(screen.getByText("Decide the auth provider.")).toBeInTheDocument()
    expect(screen.getByText("Production target is Windows.")).toBeInTheDocument()
  })

  it("separates what was decided from what was ruled out", async () => {
    mockFetchRoutes({
      "GET /conversations/c-1/context": () => jsonResponse(context()),
    })
    renderWithProviders(
      <ConversationDetailsDialog conversation={CONVERSATION} onClose={vi.fn()} />
    )

    // Listing both under one heading would misrepresent what was chosen.
    expect(await screen.findByRole("heading", { name: "Decided" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Ruled out" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Being weighed up" })).toBeInTheDocument()
    expect(screen.getByText("WebSockets")).toBeInTheDocument()
  })

  it("shows conversation-local details verbatim", async () => {
    mockFetchRoutes({
      "GET /conversations/c-1/context": () => jsonResponse(context()),
    })
    renderWithProviders(
      <ConversationDetailsDialog conversation={CONVERSATION} onClose={vi.fn()} />
    )

    // An identifier that has been paraphrased is worthless.
    expect(await screen.findByText("The property ID is 35658.")).toBeInTheDocument()
    expect(screen.getByText("The endpoint is /api/v1/chat/stream.")).toBeInTheDocument()
  })

  it("explains plainly when there is no summary yet", async () => {
    mockFetchRoutes({
      "GET /conversations/c-1/context": () =>
        jsonResponse(
          context({ summary: null, facts: [], message_count: 4, summarised_message_count: 0 })
        ),
    })
    renderWithProviders(
      <ConversationDetailsDialog conversation={CONVERSATION} onClose={vi.fn()} />
    )

    expect(
      await screen.findByText(/short enough that Bhishma still reads all of it/i)
    ).toBeInTheDocument()
    expect(screen.getByText("4 messages stored.")).toBeInTheDocument()
  })

  it("reports a failure without breaking the dialog", async () => {
    mockFetchRoutes({
      "GET /conversations/c-1/context": () =>
        errorResponse("internal_error", "Server error", 500),
    })
    renderWithProviders(
      <ConversationDetailsDialog conversation={CONVERSATION} onClose={vi.fn()} />
    )

    expect(await screen.findByText(/couldn't be loaded/i)).toBeInTheDocument()
  })

  it("distinguishes a network failure from a server error", async () => {
    mockFetchRoutes({
      "GET /conversations/c-1/context": () => {
        throw new TypeError("Failed to fetch")
      },
    })
    renderWithProviders(
      <ConversationDetailsDialog conversation={CONVERSATION} onClose={vi.fn()} />
    )

    expect(await screen.findByText(/can't connect/i)).toBeInTheDocument()
  })

  it("fetches nothing while closed", () => {
    const fetchMock = mockFetchRoutes({
      "GET /conversations/c-1/context": () => jsonResponse(context()),
      "GET /conversations": () => jsonResponse(page([CONVERSATION])),
    })
    renderWithProviders(<ConversationDetailsDialog conversation={null} onClose={vi.fn()} />)

    // The surrounding provider loads the conversation list; the dialog itself
    // must not reach for details it has not been asked to show.
    const urls = fetchMock.mock.calls.map(([input]) => String(input))
    expect(urls.some((url) => url.includes("/context"))).toBe(false)
  })

  it("says the messages are still there", async () => {
    mockFetchRoutes({
      "GET /conversations/c-1/context": () => jsonResponse(context()),
    })
    renderWithProviders(
      <ConversationDetailsDialog conversation={CONVERSATION} onClose={vi.fn()} />
    )

    // The summary is model-context infrastructure; it never replaced history.
    expect(await screen.findByText(/Nothing has been deleted/i)).toBeInTheDocument()
  })

  it("keeps implementation vocabulary out of the product surface", async () => {
    mockFetchRoutes({
      "GET /conversations/c-1/context": () => jsonResponse(context()),
    })
    const { container } = renderWithProviders(
      <ConversationDetailsDialog conversation={CONVERSATION} onClose={vi.fn()} />
    )

    await screen.findByText("Finish the SSE contract.")
    const text = (container.ownerDocument.body.textContent ?? "").toLowerCase()
    for (const word of ["token", "checkpoint", "gemini", "prompt", "summarised through"]) {
      expect(text).not.toContain(word)
    }
  })
})

describe("Sidebar conversation menu", () => {
  afterEach(() => vi.unstubAllGlobals())

  it("opens conversation details from the row menu", async () => {
    const user = userEvent.setup()
    mockFetchRoutes({
      "GET /conversations/c-1/context": () => jsonResponse(context()),
      "GET /conversations": () => jsonResponse(page([CONVERSATION])),
    })
    renderWithProviders(<Sidebar />)

    await screen.findByText("Streaming work")
    await user.click(screen.getByRole("button", { name: /actions for streaming work/i }))
    await user.click(await screen.findByRole("menuitem", { name: "Details" }))

    await waitFor(() =>
      expect(screen.getByRole("dialog")).toHaveTextContent("Conversation details")
    )
    expect(await screen.findByText("Finish the SSE contract.")).toBeInTheDocument()
  })
})
