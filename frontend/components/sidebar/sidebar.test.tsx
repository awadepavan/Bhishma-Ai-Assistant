import { screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import { Sidebar } from "./sidebar"
import {
  errorResponse,
  jsonResponse,
  makeConversation,
  mockFetchRoutes,
  page,
  renderWithProviders,
} from "@/test-utils"
import { routerMock } from "@/vitest.setup"

function daysAgo(days: number): string {
  const date = new Date()
  date.setDate(date.getDate() - days)
  return date.toISOString()
}

const CONVERSATIONS = [
  makeConversation({ id: "c-today", title: "FastAPI learning", updated_at: daysAgo(0) }),
  makeConversation({ id: "c-yesterday", title: "Python decorators", updated_at: daysAgo(1) }),
  makeConversation({ id: "c-week", title: "AI architecture", updated_at: daysAgo(4) }),
  makeConversation({ id: "c-old", title: "Old thoughts", updated_at: daysAgo(60) }),
]

describe("Sidebar", () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    routerMock.push.mockClear()
  })

  it("loads conversations and groups them by recency", async () => {
    mockFetchRoutes({ "GET /conversations": () => jsonResponse(page(CONVERSATIONS)) })
    renderWithProviders(<Sidebar />)

    expect(await screen.findByText("FastAPI learning")).toBeInTheDocument()

    // Grouping is a frontend concern; the API returns a flat, ordered list.
    expect(screen.getByRole("heading", { name: "Today" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Yesterday" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Previous 7 Days" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Older" })).toBeInTheDocument()
  })

  it("links each conversation to its own route", async () => {
    mockFetchRoutes({ "GET /conversations": () => jsonResponse(page(CONVERSATIONS)) })
    renderWithProviders(<Sidebar />)

    const link = await screen.findByRole("link", { name: "FastAPI learning" })
    expect(link).toHaveAttribute("href", "/chat/c-today")
  })

  it("navigates to a new empty chat without creating one on the backend", async () => {
    const fetchMock = mockFetchRoutes({
      "GET /conversations": () => jsonResponse(page(CONVERSATIONS)),
    })
    renderWithProviders(<Sidebar />)
    const user = userEvent.setup()

    await user.click(await screen.findByRole("button", { name: /new chat/i }))

    expect(routerMock.push).toHaveBeenCalledWith("/chat")
    // Lazy creation: no POST until the first message is actually sent.
    expect(
      fetchMock.mock.calls.some(([, init]) => (init as RequestInit)?.method === "POST")
    ).toBe(false)
  })

  it("shows an empty state when there are no conversations", async () => {
    mockFetchRoutes({ "GET /conversations": () => jsonResponse(page([])) })
    renderWithProviders(<Sidebar />)

    expect(await screen.findByText("No conversations yet.")).toBeInTheDocument()
  })

  it("reports an unreachable backend instead of rendering nothing", async () => {
    mockFetchRoutes({
      "GET /conversations": () => {
        throw new TypeError("Failed to fetch")
      },
    })
    renderWithProviders(<Sidebar />)

    expect(await screen.findByText("Can't connect to Bhishma's server.")).toBeInTheDocument()
  })

  describe("renaming", () => {
    it("renames through the API and updates the list immediately", async () => {
      const fetchMock = mockFetchRoutes({
        "GET /conversations": () => jsonResponse(page(CONVERSATIONS)),
        "PATCH /conversations/c-today": () =>
          jsonResponse(makeConversation({ id: "c-today", title: "Renamed" })),
      })
      renderWithProviders(<Sidebar />)
      const user = userEvent.setup()

      await user.click(
        await screen.findByRole("button", { name: "Actions for FastAPI learning" })
      )
      await user.click(await screen.findByRole("menuitem", { name: "Rename" }))

      const dialog = await screen.findByRole("dialog")
      const input = within(dialog).getByLabelText("Title")
      await user.clear(input)
      await user.type(input, "Renamed")
      await user.click(within(dialog).getByRole("button", { name: "Save" }))

      expect(await screen.findByText("Renamed")).toBeInTheDocument()
      expect(screen.queryByText("FastAPI learning")).not.toBeInTheDocument()

      const patch = fetchMock.mock.calls.find(
        ([, init]) => (init as RequestInit)?.method === "PATCH"
      )
      expect(JSON.parse((patch![1] as RequestInit).body as string)).toEqual({
        title: "Renamed",
      })
    })

    it("keeps the dialog open and shows the error when renaming fails", async () => {
      mockFetchRoutes({
        "GET /conversations": () => jsonResponse(page(CONVERSATIONS)),
        "PATCH /conversations/c-today": () =>
          errorResponse("conversation_not_found", "That conversation no longer exists.", 404),
      })
      renderWithProviders(<Sidebar />)
      const user = userEvent.setup()

      await user.click(
        await screen.findByRole("button", { name: "Actions for FastAPI learning" })
      )
      await user.click(await screen.findByRole("menuitem", { name: "Rename" }))
      const dialog = await screen.findByRole("dialog")
      await user.click(within(dialog).getByRole("button", { name: "Save" }))

      expect(await screen.findByRole("alert")).toHaveTextContent(
        "That conversation no longer exists."
      )
      expect(screen.getByRole("dialog")).toBeInTheDocument()
    })
  })

  describe("deleting", () => {
    it("confirms first, and says memories are kept", async () => {
      mockFetchRoutes({ "GET /conversations": () => jsonResponse(page(CONVERSATIONS)) })
      renderWithProviders(<Sidebar />)
      const user = userEvent.setup()

      await user.click(
        await screen.findByRole("button", { name: "Actions for FastAPI learning" })
      )
      await user.click(await screen.findByRole("menuitem", { name: "Delete" }))

      const dialog = await screen.findByRole("dialog")
      expect(dialog).toHaveTextContent("This removes its chat history.")
      // The distinction between history and memory is the point of this copy.
      expect(dialog).toHaveTextContent(
        "Long-term memories learned from it are not deleted"
      )
      // Nothing is removed until the user confirms.
      expect(screen.getByText("FastAPI learning")).toBeInTheDocument()
    })

    it("removes the conversation from the list after a successful delete", async () => {
      mockFetchRoutes({
        "GET /conversations": () => jsonResponse(page(CONVERSATIONS)),
        "DELETE /conversations/c-today": () => new Response(null, { status: 204 }),
      })
      renderWithProviders(<Sidebar />)
      const user = userEvent.setup()

      await user.click(
        await screen.findByRole("button", { name: "Actions for FastAPI learning" })
      )
      await user.click(await screen.findByRole("menuitem", { name: "Delete" }))
      const dialog = await screen.findByRole("dialog")
      await user.click(within(dialog).getByRole("button", { name: "Delete" }))

      await waitFor(() =>
        expect(screen.queryByText("FastAPI learning")).not.toBeInTheDocument()
      )
      // The other conversations are untouched.
      expect(screen.getByText("Python decorators")).toBeInTheDocument()
    })
  })
})
