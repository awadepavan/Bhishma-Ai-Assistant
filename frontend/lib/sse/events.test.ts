import { describe, expect, it } from "vitest"
import { isTerminal, toStreamEvent } from "./events"

const frame = (event: string, data: unknown) => ({
  event,
  data: typeof data === "string" ? data : JSON.stringify(data),
})

describe("toStreamEvent", () => {
  it("maps a conversation event", () => {
    expect(toStreamEvent(frame("conversation", { conversation_id: "c1" }))).toEqual({
      type: "conversation",
      conversationId: "c1",
      title: null,
    })
  })

  it("maps a delta event", () => {
    expect(toStreamEvent(frame("delta", { text: "hello" }))).toEqual({
      type: "delta",
      text: "hello",
    })
  })

  it("maps a memory event", () => {
    expect(toStreamEvent(frame("memory", { action: "remember", success: true }))).toEqual({
      type: "memory",
      action: "remember",
      success: true,
    })
  })

  it("maps a done event, including a null message id", () => {
    expect(
      toStreamEvent(frame("done", { message_id: null, conversation_id: "c1" }))
    ).toEqual({ type: "done", messageId: null, conversationId: "c1" })
  })

  it("maps an error event", () => {
    expect(
      toStreamEvent(frame("error", { code: "provider_quota_exceeded", message: "Limit." }))
    ).toEqual({
      type: "error",
      code: "provider_quota_exceeded",
      message: "Limit.",
    })
  })

  it("ignores an unknown event type rather than failing", () => {
    // A future backend may add events; this client must survive that.
    expect(toStreamEvent(frame("citation", { source: "x" }))).toBeNull()
  })

  it("ignores a payload that is not valid JSON", () => {
    expect(toStreamEvent({ event: "delta", data: "{not json" })).toBeNull()
  })

  it("ignores a known event missing its required field", () => {
    expect(toStreamEvent(frame("delta", { notText: 1 }))).toBeNull()
    expect(toStreamEvent(frame("conversation", {}))).toBeNull()
  })

  it("falls back to a safe message for a malformed error event", () => {
    const event = toStreamEvent(frame("error", {}))

    expect(event).toEqual({
      type: "error",
      code: "internal_error",
      message: "Something went wrong. Please try again.",
    })
  })
})

describe("isTerminal", () => {
  it("treats only done and error as terminal", () => {
    expect(isTerminal({ type: "done", messageId: null, conversationId: "c" })).toBe(true)
    expect(isTerminal({ type: "error", code: "x", message: "y" })).toBe(true)

    // Neither a conversation event nor a memory event ends a stream.
    expect(isTerminal({ type: "delta", text: "a" })).toBe(false)
    expect(isTerminal({ type: "memory", action: "remember", success: true })).toBe(false)
    expect(
      isTerminal({ type: "conversation", conversationId: "c", title: null })
    ).toBe(false)
  })
})

describe("status event", () => {
  it("maps the preparing_context state", () => {
    expect(toStreamEvent(frame("status", { state: "preparing_context" }))).toEqual({
      type: "status",
      state: "preparing_context",
    })
  })

  it("ignores an unrecognised state rather than showing it", () => {
    // The state becomes user-visible text, so an unknown one is dropped
    // instead of being rendered raw.
    expect(toStreamEvent(frame("status", { state: "reticulating_splines" }))).toBeNull()
    expect(toStreamEvent(frame("status", {}))).toBeNull()
  })

  it("does not end a stream", () => {
    expect(isTerminal({ type: "status", state: "preparing_context" })).toBe(false)
  })
})
