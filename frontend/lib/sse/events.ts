/**
 * Bhishma's stream protocol, as a discriminated union.
 *
 * The backend documents six events. Only `done` and `error` terminate a
 * stream — never a chunk boundary, a blank read, or a `memory` event. Unknown
 * event names are ignored rather than treated as failures, so a future backend
 * can add events without breaking this client.
 */

import type { SseFrame } from "./parser"

export interface ConversationStreamEvent {
  type: "conversation"
  conversationId: string
  title: string | null
}

/**
 * A coarse phase name for a turn that will take a moment longer.
 *
 * Optional in the protocol: it appears at most once, before any delta, on the
 * occasional turn that pauses to catch up on a long conversation. Ignoring it
 * entirely would still be correct behaviour.
 */
export interface StatusStreamEvent {
  type: "status"
  state: "preparing_context"
}

export interface DeltaStreamEvent {
  type: "delta"
  text: string
}

export interface MemoryStreamEvent {
  type: "memory"
  action: string
  success: boolean
}

export interface DoneStreamEvent {
  type: "done"
  messageId: string | null
  conversationId: string
}

export interface ErrorStreamEvent {
  type: "error"
  code: string
  message: string
}

export type BhishmaStreamEvent =
  | ConversationStreamEvent
  | StatusStreamEvent
  | DeltaStreamEvent
  | MemoryStreamEvent
  | DoneStreamEvent
  | ErrorStreamEvent

/** True for the two events that end a stream. */
export function isTerminal(event: BhishmaStreamEvent): boolean {
  return event.type === "done" || event.type === "error"
}

/**
 * Map one raw frame onto the protocol.
 *
 * Returns null for anything unrecognised — an unknown event name, or a payload
 * that isn't the JSON object the protocol promises. A malformed frame must not
 * throw: that would abort a stream that is otherwise fine.
 */
export function toStreamEvent(frame: SseFrame): BhishmaStreamEvent | null {
  let payload: Record<string, unknown>
  try {
    const parsed: unknown = JSON.parse(frame.data)
    if (typeof parsed !== "object" || parsed === null) return null
    payload = parsed as Record<string, unknown>
  } catch {
    if (process.env.NODE_ENV === "development") {
      console.warn("[bhishma] unparseable SSE payload for event:", frame.event)
    }
    return null
  }

  switch (frame.event) {
    case "conversation":
      if (typeof payload.conversation_id !== "string") return null
      return {
        type: "conversation",
        conversationId: payload.conversation_id,
        title: typeof payload.title === "string" ? payload.title : null,
      }

    case "status":
      // Only the one state is understood. An unrecognised state is dropped
      // rather than shown, since the label is user-visible text.
      if (payload.state !== "preparing_context") return null
      return { type: "status", state: "preparing_context" }

    case "delta":
      if (typeof payload.text !== "string") return null
      return { type: "delta", text: payload.text }

    case "memory":
      if (typeof payload.action !== "string") return null
      return {
        type: "memory",
        action: payload.action,
        success: payload.success !== false,
      }

    case "done":
      if (typeof payload.conversation_id !== "string") return null
      return {
        type: "done",
        messageId:
          typeof payload.message_id === "string" ? payload.message_id : null,
        conversationId: payload.conversation_id,
      }

    case "error":
      return {
        type: "error",
        code: typeof payload.code === "string" ? payload.code : "internal_error",
        message:
          typeof payload.message === "string"
            ? payload.message
            : "Something went wrong. Please try again.",
      }

    default:
      if (process.env.NODE_ENV === "development") {
        console.warn("[bhishma] ignoring unknown SSE event:", frame.event)
      }
      return null
  }
}
