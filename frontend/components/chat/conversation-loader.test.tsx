import { screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ConversationLoader } from "./conversation-loader"
import {
  emptyPage,
  errorResponse,
  jsonResponse,
  makeConversation,
  mockFetchRoutes,
  renderWithProviders,
} from "@/test-utils"

const ID = "33333333-3333-3333-3333-333333333333"

const DETAIL = {
  ...makeConversation({ id: ID, title: "Python decorators" }),
  messages: [
    { id: "m1", role: "user", content: "What is a decorator?", created_at: "" },
    { id: "m2", role: "assistant", content: "A decorator wraps a function.", created_at: "" },
  ],
}

describe("ConversationLoader", () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it("loads the conversation from the API rather than from memory", async () => {
    // This is what makes a refresh or a pasted link work: the backend is the
    // source of truth, not any in-memory React state.
    mockFetchRoutes({
      ["GET /conversations/" + ID]: () => jsonResponse(DETAIL),
      "GET /conversations": () => jsonResponse(emptyPage),
    })
    renderWithProviders(<ConversationLoader conversationId={ID} />)

    expect(await screen.findByText("What is a decorator?")).toBeInTheDocument()
    expect(screen.getByText("A decorator wraps a function.")).toBeInTheDocument()
  })

  it("uses the backend's title, never a generated one", async () => {
    mockFetchRoutes({
      ["GET /conversations/" + ID]: () => jsonResponse(DETAIL),
      "GET /conversations": () => jsonResponse(emptyPage),
    })
    renderWithProviders(<ConversationLoader conversationId={ID} />)

    expect(
      await screen.findByRole("heading", { name: "Python decorators" })
    ).toBeInTheDocument()
    await waitFor(() => expect(document.title).toBe("Python decorators — Bhishma"))
  })

  it("offers a way out when the conversation does not exist", async () => {
    mockFetchRoutes({
      ["GET /conversations/" + ID]: () =>
        errorResponse("conversation_not_found", "That conversation no longer exists.", 404),
      "GET /conversations": () => jsonResponse(emptyPage),
    })
    renderWithProviders(<ConversationLoader conversationId={ID} />)

    expect(
      await screen.findByText("This conversation could not be found.")
    ).toBeInTheDocument()
    // Never a dead end: there is always a way back into the product.
    expect(screen.getByRole("link", { name: "Start a new chat" })).toHaveAttribute(
      "href",
      "/chat"
    )
  })

  it("retries a failed load", async () => {
    let attempt = 0
    mockFetchRoutes({
      ["GET /conversations/" + ID]: () => {
        attempt += 1
        if (attempt === 1) throw new TypeError("Failed to fetch")
        return jsonResponse(DETAIL)
      },
      "GET /conversations": () => jsonResponse(emptyPage),
    })
    renderWithProviders(<ConversationLoader conversationId={ID} />)
    const user = userEvent.setup()

    expect(await screen.findByText("Can't connect to Bhishma's server.")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Retry" }))

    expect(await screen.findByText("What is a decorator?")).toBeInTheDocument()
  })
})
