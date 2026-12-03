import { screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ChatView } from "./chat-view"
import {
  emptyPage,
  errorResponse,
  frame,
  jsonResponse,
  mockFetchRoutes,
  renderWithProviders,
  sseResponse,
} from "@/test-utils"

const CONVERSATION_ID = "11111111-1111-1111-1111-111111111111"

/** Streams a normal reply as several separate delta frames. */
function replyStream(parts: string[], messageId = "message-1") {
  return sseResponse([
    frame("conversation", { conversation_id: CONVERSATION_ID, title: null }),
    ...parts.map((text) => frame("delta", { text })),
    frame("done", { message_id: messageId, conversation_id: CONVERSATION_ID }),
  ])
}

async function send(text: string) {
  const user = userEvent.setup()
  const input = screen.getByRole("textbox", { name: /message bhishma/i })
  await user.type(input, text)
  await user.click(screen.getByRole("button", { name: /send message/i }))
  return user
}

describe("ChatView", () => {
  beforeEach(() => {
    // The URL is rewritten in place when a conversation is created.
    vi.spyOn(window.history, "replaceState").mockImplementation(() => {})
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it("shows the welcome state for a new conversation", async () => {
    mockFetchRoutes({ "GET /conversations": () => jsonResponse(emptyPage) })
    renderWithProviders(<ChatView />)

    expect(await screen.findByText("Your personal AI assistant. Ask me anything.")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "What do you remember about me?" })).toBeInTheDocument()
  })

  it("shows the user's message immediately and streams the reply into one response", async () => {
    mockFetchRoutes({
      "GET /conversations": () => jsonResponse(emptyPage),
      "POST /chat/stream": () => replyStream(["Bhishma ", "web ", "online"]),
    })
    renderWithProviders(<ChatView />)

    await send("Reply with exactly: Bhishma web online")

    expect(screen.getByText("Reply with exactly: Bhishma web online")).toBeInTheDocument()

    // Three delta frames must produce one assistant message, not three.
    await waitFor(() =>
      expect(screen.getByText("Bhishma web online")).toBeInTheDocument()
    )
    expect(screen.queryByText("Bhishma web")).not.toBeInTheDocument()
  })

  it("clears the composer once a message is sent", async () => {
    mockFetchRoutes({
      "GET /conversations": () => jsonResponse(emptyPage),
      "POST /chat/stream": () => replyStream(["ok"]),
    })
    renderWithProviders(<ChatView />)

    await send("Hello")

    const input = screen.getByRole("textbox", { name: /message bhishma/i })
    await waitFor(() => expect(input).toHaveValue(""))
  })

  it("will not send a blank message", async () => {
    mockFetchRoutes({ "GET /conversations": () => jsonResponse(emptyPage) })
    renderWithProviders(<ChatView />)
    const user = userEvent.setup()

    const input = await screen.findByRole("textbox", { name: /message bhishma/i })
    await user.type(input, "   ")

    // Whitespace alone leaves the send button disabled.
    expect(screen.getByRole("button", { name: /send message/i })).toBeDisabled()
  })

  it("sends on Enter and inserts a newline on Shift+Enter", async () => {
    const fetchMock = mockFetchRoutes({
      "GET /conversations": () => jsonResponse(emptyPage),
      "POST /chat/stream": () => replyStream(["ok"]),
    })
    renderWithProviders(<ChatView />)
    const user = userEvent.setup()

    const input = await screen.findByRole("textbox", { name: /message bhishma/i })
    await user.type(input, "first{Shift>}{Enter}{/Shift}second")
    expect(input).toHaveValue("first\nsecond")

    await user.type(input, "{Enter}")
    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(([url]) => String(url).includes("/chat/stream"))
      ).toBe(true)
    )
  })

  it("rewrites the URL when a new conversation is created, without navigating", async () => {
    mockFetchRoutes({
      "GET /conversations": () => jsonResponse(emptyPage),
      "POST /chat/stream": () => replyStream(["hi"]),
    })
    renderWithProviders(<ChatView />)

    await send("Hello")

    await waitFor(() =>
      expect(window.history.replaceState).toHaveBeenCalledWith(
        null,
        "",
        `/chat/${CONVERSATION_ID}`
      )
    )
  })

  it("sends the conversation id when continuing an existing conversation", async () => {
    const fetchMock = mockFetchRoutes({
      "GET /conversations": () => jsonResponse(emptyPage),
      "POST /chat/stream": () => replyStream(["Sapphire."]),
    })
    renderWithProviders(<ChatView conversationId={CONVERSATION_ID} />)

    await send("What is my UI test word?")

    await waitFor(() => {
      const call = fetchMock.mock.calls.find(([url]) =>
        String(url).includes("/chat/stream")
      )
      const body = (call?.[1] as RequestInit | undefined)?.body
      expect(JSON.parse(String(body))).toEqual({
        message: "What is my UI test word?",
        conversation_id: CONVERSATION_ID,
      })
    })
  })

  it("renders prior messages in order", async () => {
    mockFetchRoutes({ "GET /conversations": () => jsonResponse(emptyPage) })
    renderWithProviders(
      <ChatView
        conversationId={CONVERSATION_ID}
        initialMessages={[
          { id: "m1", role: "user", content: "First question", created_at: "" },
          { id: "m2", role: "assistant", content: "First answer", created_at: "" },
          { id: "m3", role: "user", content: "Second question", created_at: "" },
        ]}
      />
    )

    const rendered = await screen.findByText("First question")
    const all = screen.getAllByText(/First question|First answer|Second question/)
    expect(all.map((node) => node.textContent)).toEqual([
      "First question",
      "First answer",
      "Second question",
    ])
    expect(rendered).toBeInTheDocument()
  })

  it("shows a memory indicator when the turn saved something", async () => {
    mockFetchRoutes({
      "GET /conversations": () => jsonResponse(emptyPage),
      "POST /chat/stream": () =>
        sseResponse([
          frame("conversation", { conversation_id: CONVERSATION_ID, title: null }),
          frame("delta", { text: "Noted." }),
          frame("memory", { action: "remember", success: true }),
          frame("done", { message_id: "m1", conversation_id: CONVERSATION_ID }),
        ]),
    })
    renderWithProviders(<ChatView />)

    await send("Remember that my UI test project is Bhishma.")

    expect(await screen.findByText("Saved to memory")).toBeInTheDocument()
  })

  it("does not treat a memory event as the end of a stream", async () => {
    mockFetchRoutes({
      "GET /conversations": () => jsonResponse(emptyPage),
      "POST /chat/stream": () =>
        sseResponse([
          frame("conversation", { conversation_id: CONVERSATION_ID, title: null }),
          frame("delta", { text: "Before. " }),
          frame("memory", { action: "remember", success: true }),
          // Deltas after the memory event must still be rendered.
          frame("delta", { text: "After." }),
          frame("done", { message_id: "m1", conversation_id: CONVERSATION_ID }),
        ]),
    })
    renderWithProviders(<ChatView />)

    await send("Remember something")

    expect(await screen.findByText("Before. After.")).toBeInTheDocument()
  })

  it("ignores an unknown event type mid-stream", async () => {
    mockFetchRoutes({
      "GET /conversations": () => jsonResponse(emptyPage),
      "POST /chat/stream": () =>
        sseResponse([
          frame("conversation", { conversation_id: CONVERSATION_ID, title: null }),
          frame("citation", { source: "something new" }),
          frame("delta", { text: "Still fine." }),
          frame("done", { message_id: "m1", conversation_id: CONVERSATION_ID }),
        ]),
    })
    renderWithProviders(<ChatView />)

    await send("Hello")

    expect(await screen.findByText("Still fine.")).toBeInTheDocument()
  })

  it("renders regardless of how the stream is chunked", async () => {
    // One frame split across three chunks, plus two frames in one chunk.
    mockFetchRoutes({
      "GET /conversations": () => jsonResponse(emptyPage),
      "POST /chat/stream": () =>
        sseResponse([
          frame("conversation", { conversation_id: CONVERSATION_ID, title: null }) +
            'event: delta\ndata: {"te',
          'xt":"chunk-proof"}\n',
          "\n" + frame("done", { message_id: "m1", conversation_id: CONVERSATION_ID }),
        ]),
    })
    renderWithProviders(<ChatView />)

    await send("Hello")

    expect(await screen.findByText("chunk-proof")).toBeInTheDocument()
  })

  describe("errors", () => {
    it("shows the backend's safe message for a stream error event", async () => {
      mockFetchRoutes({
        "GET /conversations": () => jsonResponse(emptyPage),
        "POST /chat/stream": () =>
          sseResponse([
            frame("conversation", { conversation_id: CONVERSATION_ID, title: null }),
            frame("error", {
              code: "provider_quota_exceeded",
              message: "Bhishma has reached the current usage limit.",
            }),
          ]),
      })
      renderWithProviders(<ChatView />)

      await send("Hello")

      const alert = await screen.findByRole("alert")
      expect(alert).toHaveTextContent("Bhishma has reached the current usage limit.")
      // Retrying a quota failure immediately cannot help, so no Retry is offered.
      expect(screen.queryByRole("button", { name: "Retry" })).not.toBeInTheDocument()
    })

    it("offers Retry when the turn produced nothing", async () => {
      mockFetchRoutes({
        "GET /conversations": () => jsonResponse(emptyPage),
        "POST /chat/stream": () =>
          errorResponse("database_unavailable", "Bhishma's storage is unavailable.", 503),
      })
      renderWithProviders(<ChatView />)

      await send("Hello")

      expect(await screen.findByRole("button", { name: "Retry" })).toBeInTheDocument()
    })

    it("resends only the assistant turn on retry, never a duplicate user message", async () => {
      let attempt = 0
      mockFetchRoutes({
        "GET /conversations": () => jsonResponse(emptyPage),
        "POST /chat/stream": () => {
          attempt += 1
          return attempt === 1
            ? errorResponse("database_unavailable", "Storage unavailable.", 503)
            : replyStream(["Recovered."])
        },
      })
      renderWithProviders(<ChatView />)

      const user = await send("Only once")
      await user.click(await screen.findByRole("button", { name: "Retry" }))

      expect(await screen.findByText("Recovered.")).toBeInTheDocument()
      expect(screen.getAllByText("Only once")).toHaveLength(1)
    })

    it("shows a connection message when the backend is unreachable", async () => {
      mockFetchRoutes({
        "GET /conversations": () => jsonResponse(emptyPage),
        "POST /chat/stream": () => {
          throw new TypeError("Failed to fetch")
        },
      })
      renderWithProviders(<ChatView />)

      await send("Hello")

      expect(await screen.findByText("Can't connect to Bhishma's server.")).toBeInTheDocument()
    })
  })
  describe("a turn that pauses to catch up", () => {
    it("clears the label as soon as the answer starts", async () => {
      mockFetchRoutes({
        "GET /conversations": () => jsonResponse(emptyPage),
        "POST /chat/stream": () =>
          sseResponse([
            frame("conversation", { conversation_id: CONVERSATION_ID, title: null }),
            frame("status", { state: "preparing_context" }),
            frame("delta", { text: "We chose SSE." }),
            frame("done", { message_id: "m-1", conversation_id: CONVERSATION_ID }),
          ]),
      })
      renderWithProviders(<ChatView />)

      await send("Which streaming approach?")

      expect(await screen.findByText("We chose SSE.")).toBeInTheDocument()
      expect(
        screen.queryByText("Catching up on this conversation")
      ).not.toBeInTheDocument()
    })

    it("is not required: a turn without it behaves exactly as before", async () => {
      mockFetchRoutes({
        "GET /conversations": () => jsonResponse(emptyPage),
        "POST /chat/stream": () => replyStream(["Straight ", "to it."]),
      })
      renderWithProviders(<ChatView />)

      await send("Hello")

      expect(await screen.findByText("Straight to it.")).toBeInTheDocument()
      expect(
        screen.queryByText("Catching up on this conversation")
      ).not.toBeInTheDocument()
    })
  })
})
