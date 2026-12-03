import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { AssistantMessage } from "./chat-message"
import type { ChatMessage } from "@/types/chat"

/**
 * The label shown on the occasional turn that pauses to catch up on a long
 * conversation.
 *
 * Rendered here directly rather than through a stream: the label exists for
 * the gap between the request and the first token, and a test that raced a
 * finished stream would be asserting on timing rather than on behaviour.
 */
function message(overrides: Partial<ChatMessage> = {}): ChatMessage {
  return { id: "a-1", role: "assistant", content: "", status: "streaming", ...overrides }
}

describe("preparing-context label", () => {
  it("says what the user is waiting for", () => {
    render(<AssistantMessage message={message({ preparing: true })} />)

    expect(screen.getByText("Catching up on this conversation")).toBeInTheDocument()
  })

  it("names nothing about the machinery behind it", () => {
    render(<AssistantMessage message={message({ preparing: true })} />)

    const body = (document.body.textContent ?? "").toLowerCase()
    for (const word of ["summar", "gemini", "token", "checkpoint", "model"]) {
      expect(body).not.toContain(word)
    }
  })

  it("is announced to assistive technology", () => {
    render(<AssistantMessage message={message({ preparing: true })} />)

    expect(
      screen.getByText("Bhishma is catching up on this conversation")
    ).toBeInTheDocument()
  })

  it("is absent on an ordinary turn", () => {
    render(<AssistantMessage message={message()} />)

    expect(screen.queryByText("Catching up on this conversation")).not.toBeInTheDocument()
    expect(screen.getByText("Bhishma is responding")).toBeInTheDocument()
  })

  it("is gone once the answer has started", () => {
    render(
      <AssistantMessage
        message={message({ preparing: true, content: "We chose SSE." })}
      />
    )

    expect(screen.getByText("We chose SSE.")).toBeInTheDocument()
    expect(screen.queryByText("Catching up on this conversation")).not.toBeInTheDocument()
  })
})
