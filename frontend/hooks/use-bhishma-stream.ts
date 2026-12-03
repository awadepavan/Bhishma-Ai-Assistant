"use client"

/**
 * Transport hook: runs one streamed turn and reports protocol events.
 *
 * It knows nothing about messages or rendering — that is `useChat`'s job.
 * This keeps the awkward parts (abort handling, reader cleanup, the difference
 * between "cancelled" and "failed") in one testable place.
 */

import { useCallback, useEffect, useRef, useState } from "react"
import { BhishmaApiError, ERROR_CODES, streamChat, toApiError, type ChatInput } from "@/lib/api"
import type { BhishmaStreamEvent } from "@/lib/sse/events"

/**
 * One explicit state, rather than several booleans that can contradict each
 * other. There is no way to be both `streaming` and `error` here.
 */
export type StreamStatus = "idle" | "sending" | "streaming" | "completed" | "error"

export interface StreamHandlers {
  onConversation?: (conversationId: string, title: string | null) => void
  /** A turn is pausing to catch up on a long conversation. Optional. */
  onStatus?: (state: "preparing_context") => void
  onDelta?: (text: string) => void
  onMemory?: (action: string, success: boolean) => void
  onDone?: (messageId: string | null, conversationId: string) => void
  /** Called for a stream `error` event and for transport failures alike. */
  onError?: (error: BhishmaApiError) => void
  /** Called when the user pressed Stop. Not an error. */
  onCancelled?: () => void
}

export interface UseBhishmaStream {
  status: StreamStatus
  /** True while a request is in flight or a stream is open. */
  isActive: boolean
  start: (input: ChatInput, handlers?: StreamHandlers) => Promise<void>
  stop: () => void
  reset: () => void
}

export function useBhishmaStream(): UseBhishmaStream {
  const [status, setStatus] = useState<StreamStatus>("idle")
  const controllerRef = useRef<AbortController | null>(null)
  const cancelledRef = useRef(false)
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      // Leaving the page must not leave a stream running.
      controllerRef.current?.abort()
      controllerRef.current = null
    }
  }, [])

  const safeSetStatus = useCallback((next: StreamStatus) => {
    if (mountedRef.current) setStatus(next)
  }, [])

  const stop = useCallback(() => {
    if (!controllerRef.current) return
    cancelledRef.current = true
    controllerRef.current.abort()
    controllerRef.current = null
  }, [])

  const reset = useCallback(() => {
    cancelledRef.current = false
    safeSetStatus("idle")
  }, [safeSetStatus])

  const start = useCallback(
    async (input: ChatInput, handlers: StreamHandlers = {}) => {
      // A previous run must be fully torn down before another begins,
      // otherwise a cancelled stream could still write into the new turn.
      controllerRef.current?.abort()
      const controller = new AbortController()
      controllerRef.current = controller
      cancelledRef.current = false

      safeSetStatus("sending")

      try {
        for await (const event of streamChat(input, controller.signal)) {
          if (controller.signal.aborted) break
          handleEvent(event, handlers, safeSetStatus)
          if (event.type === "done" || event.type === "error") {
            // These are the only two terminal events. Everything else —
            // including a `memory` event or a chunk boundary — continues.
            safeSetStatus(event.type === "done" ? "completed" : "error")
            return
          }
        }
        // The body ended without a terminator: the connection dropped mid-turn.
        if (cancelledRef.current) {
          handlers.onCancelled?.()
          safeSetStatus("completed")
        } else {
          // Distinct from a network error: the request did reach the
          // backend and started replying, then the connection died.
          handlers.onError?.(
            new BhishmaApiError(
              "The connection to Bhishma was interrupted.",
              ERROR_CODES.streamInterrupted,
              0
            )
          )
          safeSetStatus("error")
        }
      } catch (error) {
        const apiError = toApiError(error)
        if (cancelledRef.current || apiError.code === ERROR_CODES.aborted) {
          handlers.onCancelled?.()
          safeSetStatus("completed")
          return
        }
        handlers.onError?.(apiError)
        safeSetStatus("error")
      } finally {
        if (controllerRef.current === controller) controllerRef.current = null
      }
    },
    [safeSetStatus]
  )

  return {
    status,
    isActive: status === "sending" || status === "streaming",
    start,
    stop,
    reset,
  }
}

function handleEvent(
  event: BhishmaStreamEvent,
  handlers: StreamHandlers,
  setStatus: (status: StreamStatus) => void
): void {
  switch (event.type) {
    case "conversation":
      handlers.onConversation?.(event.conversationId, event.title)
      break
    case "status":
      handlers.onStatus?.(event.state)
      break
    case "delta":
      setStatus("streaming")
      handlers.onDelta?.(event.text)
      break
    case "memory":
      handlers.onMemory?.(event.action, event.success)
      break
    case "done":
      handlers.onDone?.(event.messageId, event.conversationId)
      break
    case "error":
      handlers.onError?.(new BhishmaApiError(event.message, event.code, 200))
      break
  }
}
