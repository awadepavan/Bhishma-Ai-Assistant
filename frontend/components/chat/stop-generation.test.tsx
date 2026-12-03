import { screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ChatView } from "./chat-view"
import {
  emptyPage,
  frame,
  jsonResponse,
  mockFetchRoutes,
  renderWithProviders,
} from "@/test-utils"

const CONVERSATION_ID = "22222222-2222-2222-2222-222222222222"

/**
 * A stream the test drives by hand: it emits what it is told and then waits,
 * so Stop can be pressed while generation is genuinely in flight.
 */
function controllableStream() {
  const encoder = new TextEncoder()
  let controller: ReadableStreamDefaultController<Uint8Array>

  const body = new ReadableStream<Uint8Array>({
    start(streamController) {
      controller = streamController
    },
    cancel() {
      // Aborting the fetch cancels the body; nothing more to clean up.
    },
  })

  return {
    response: new Response(body, {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    }),
    emit(text: string) {
      controller.enqueue(encoder.encode(text))
    },
    close() {
      controller.close()
    },
    /**
     * Real `fetch` errors the response body when its signal aborts. The mock
     * has to do the same, or a cancelled read would simply hang and the test
     * would prove nothing about cancellation.
     */
    attach(signal: AbortSignal | null | undefined) {
      signal?.addEventListener("abort", () => {
        try {
          controller.error(new DOMException("The operation was aborted.", "AbortError"))
        } catch {
          // Already closed.
        }
      })
    },
  }
}

async function send(text: string) {
  const user = userEvent.setup()
  await user.type(screen.getByRole("textbox", { name: /message bhishma/i }), text)
  await user.click(screen.getByRole("button", { name: /send message/i }))
  return user
}

describe("stopping generation", () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it("offers Stop while streaming and keeps the text already received", async () => {
    const stream = controllableStream()
    mockFetchRoutes({
      "GET /conversations": () => jsonResponse(emptyPage),
      "POST /chat/stream": (_url, init) => {
        stream.attach(init?.signal)
        return stream.response
      },
    })
    renderWithProviders(<ChatView />)

    const user = await send("Count slowly")

    stream.emit(frame("conversation", { conversation_id: CONVERSATION_ID, title: null }))
    stream.emit(frame("delta", { text: "one two " }))

    // Stop replaces Send only while a turn is actually running.
    const stop = await screen.findByRole("button", { name: /stop generating/i })
    expect(await screen.findByText("one two")).toBeInTheDocument()

    await user.click(stop)

    // The partial answer stays; it is not discarded or replaced by an error.
    expect(await screen.findByText("one two")).toBeInTheDocument()
    expect(await screen.findByText("Stopped by you.")).toBeInTheDocument()
    // No `done` arrived, so nothing pretends the turn succeeded.
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()

    await waitFor(() =>
      expect(screen.getByRole("button", { name: /send message/i })).toBeInTheDocument()
    )
  })

  it("aborts the underlying request when Stop is pressed", async () => {
    const stream = controllableStream()
    let signal: AbortSignal | undefined

    mockFetchRoutes({
      "GET /conversations": () => jsonResponse(emptyPage),
      "POST /chat/stream": (_url, init) => {
        signal = init?.signal ?? undefined
        stream.attach(init?.signal)
        return stream.response
      },
    })
    renderWithProviders(<ChatView />)

    const user = await send("Hello")
    stream.emit(frame("conversation", { conversation_id: CONVERSATION_ID, title: null }))
    stream.emit(frame("delta", { text: "partial" }))

    await user.click(await screen.findByRole("button", { name: /stop generating/i }))

    await waitFor(() => expect(signal?.aborted).toBe(true))
  })

  it("sends the next message normally after a cancelled stream", async () => {
    const first = controllableStream()
    let call = 0

    const fetchMock = mockFetchRoutes({
      "GET /conversations": () => jsonResponse(emptyPage),
      "POST /chat/stream": (_url, init) => {
        call += 1
        if (call === 1) {
          first.attach(init?.signal)
          return first.response
        }
        return new Response(
          new ReadableStream<Uint8Array>({
            start(controller) {
              const encoder = new TextEncoder()
              controller.enqueue(
                encoder.encode(
                  frame("conversation", {
                    conversation_id: CONVERSATION_ID,
                    title: null,
                  }) +
                    frame("delta", { text: "Second reply." }) +
                    frame("done", {
                      message_id: "m2",
                      conversation_id: CONVERSATION_ID,
                    })
                )
              )
              controller.close()
            },
          }),
          { status: 200, headers: { "Content-Type": "text/event-stream" } }
        )
      },
    })
    renderWithProviders(<ChatView />)

    const user = await send("First message")
    first.emit(frame("conversation", { conversation_id: CONVERSATION_ID, title: null }))
    first.emit(frame("delta", { text: "cut short" }))
    await user.click(await screen.findByRole("button", { name: /stop generating/i }))
    await screen.findByText("Stopped by you.")

    // The controller, reader and stream state must all be clean by now.
    const input = screen.getByRole("textbox", { name: /message bhishma/i })
    await user.type(input, "Second message")
    await user.click(screen.getByRole("button", { name: /send message/i }))

    expect(await screen.findByText("Second reply.")).toBeInTheDocument()
    expect(
      fetchMock.mock.calls.filter(([url]) => String(url).includes("/chat/stream"))
    ).toHaveLength(2)
  })

  it("reports an interrupted stream that ends without a terminator", async () => {
    const stream = controllableStream()
    mockFetchRoutes({
      "GET /conversations": () => jsonResponse(emptyPage),
      "POST /chat/stream": (_url, init) => {
        stream.attach(init?.signal)
        return stream.response
      },
    })
    renderWithProviders(<ChatView />)

    await send("Hello")
    stream.emit(frame("conversation", { conversation_id: CONVERSATION_ID, title: null }))
    stream.emit(frame("delta", { text: "half an ans" }))
    // The connection drops: no `done`, no `error`, just an ended body.
    stream.close()

    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent("The connection to Bhishma was interrupted.")
    // What did arrive is still on screen.
    expect(screen.getByText("half an ans")).toBeInTheDocument()
  })
})
