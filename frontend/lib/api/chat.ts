/**
 * Chat transport.
 *
 * The backend streams over `POST`, which the browser's `EventSource` cannot
 * do — it only issues `GET`. So the stream is read with `fetch` plus a
 * `ReadableStream` and Bhishma's own frame parser. Changing the backend to
 * `GET` purely to suit `EventSource` would be the wrong trade.
 */

import { BhishmaApiError, apiRequest, buildUrl, getAuthHeaders, toApiError } from "./client"
import { SseByteDecoder } from "@/lib/sse/parser"
import { toStreamEvent, type BhishmaStreamEvent } from "@/lib/sse/events"
import type { ChatResponse } from "@/types/api"

export interface ChatInput {
  message: string
  conversationId?: string | null
}

/** Non-streaming turn. Same cost as the streaming one: a single model request. */
export function sendChat(input: ChatInput, signal?: AbortSignal): Promise<ChatResponse> {
  return apiRequest<ChatResponse>("/chat", {
    method: "POST",
    body: { message: input.message, conversation_id: input.conversationId ?? null },
    signal,
  })
}

/**
 * Stream one turn, yielding protocol events in order.
 *
 * Failures *before* the stream opens arrive as a normal HTTP error and are
 * thrown as a `BhishmaApiError`. Once the stream is open the status is already
 * committed, so later failures arrive as an `error` event instead.
 */
export async function* streamChat(
  input: ChatInput,
  signal?: AbortSignal
): AsyncGenerator<BhishmaStreamEvent> {
  let response: Response
  try {
    response = await fetch(buildUrl("/chat/stream"), {
      method: "POST",
      signal,
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
        ...getAuthHeaders(),
      },
      body: JSON.stringify({
        message: input.message,
        conversation_id: input.conversationId ?? null,
      }),
    })
  } catch (error) {
    throw toApiError(error)
  }

  if (!response.ok || !response.body) {
    throw await errorFromStreamResponse(response)
  }

  const reader = response.body.getReader()
  const decoder = new SseByteDecoder()

  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      for (const frame of decoder.push(value)) {
        const event = toStreamEvent(frame)
        // A blank read or an unknown event is not a completion signal.
        if (event) yield event
      }
    }
    for (const frame of decoder.flush()) {
      const event = toStreamEvent(frame)
      if (event) yield event
    }
  } finally {
    // Releasing the lock lets an aborted stream be garbage collected promptly
    // instead of pinning the connection.
    try {
      reader.releaseLock()
    } catch {
      // Already released by an abort; nothing to do.
    }
  }
}

/** The stream never started, so this is an ordinary error envelope. */
async function errorFromStreamResponse(response: Response) {
  let code = "http_error"
  let message = "Something went wrong. Please try again."
  try {
    const body = await response.json()
    if (body?.error?.message) {
      code = body.error.code || code
      message = body.error.message
    }
  } catch {
    // Non-JSON body; keep the generic message.
  }
  return new BhishmaApiError(message, code, response.status)
}
