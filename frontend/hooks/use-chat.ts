"use client"

/**
 * Chat state for one conversation.
 *
 * Holds the message list, drives the stream, and owns the rules that are easy
 * to get subtly wrong: exactly one assistant message per turn, cancellation
 * that keeps the text already received, and a retry that cannot silently
 * duplicate a turn.
 */

import { useCallback, useRef, useState } from "react"
import { useBhishmaStream, type StreamStatus } from "./use-bhishma-stream"
import { BhishmaApiError, ERROR_CODES } from "@/lib/api"
import type { ApiMessage } from "@/types/api"
import type { ChatMessage } from "@/types/chat"

let localIdCounter = 0
function localId(prefix: string): string {
  localIdCounter += 1
  return `${prefix}-${localIdCounter}`
}

export interface UseChatOptions {
  initialConversationId?: string | null
  initialMessages?: ApiMessage[]
  /** Fired once when a turn creates a conversation, so the sidebar can update. */
  onConversationCreated?: (conversationId: string) => void
  /** Fired after a turn completes, so the sidebar can refresh title/updated_at. */
  onTurnComplete?: (conversationId: string) => void
}

export interface UseChat {
  messages: ChatMessage[]
  conversationId: string | null
  status: StreamStatus
  isStreaming: boolean
  error: BhishmaApiError | null
  sendMessage: (text: string) => void
  stopGeneration: () => void
  /** Present only when the last turn failed before anything was persisted. */
  retry: (() => void) | null
  dismissError: () => void
  setMessages: (messages: ChatMessage[]) => void
}

export function fromApiMessages(messages: ApiMessage[]): ChatMessage[] {
  return messages
    .filter((message) => message.role === "user" || message.role === "assistant")
    .map((message) => ({
      id: message.id,
      role: message.role as "user" | "assistant",
      content: message.content,
      status: "complete" as const,
      serverMessageId: message.id,
    }))
}

export function useChat(options: UseChatOptions = {}): UseChat {
  const { onConversationCreated, onTurnComplete } = options

  const [messages, setMessages] = useState<ChatMessage[]>(() =>
    fromApiMessages(options.initialMessages ?? [])
  )
  const [conversationId, setConversationId] = useState<string | null>(
    options.initialConversationId ?? null
  )
  const [error, setError] = useState<BhishmaApiError | null>(null)
  const stream = useBhishmaStream()

  // The assistant message being filled in, and whether anything reached it.
  const activeAssistantId = useRef<string | null>(null)
  const receivedText = useRef(false)
  const lastUserText = useRef<string | null>(null)
  const [retryable, setRetryable] = useState(false)

  const updateAssistant = useCallback(
    (updater: (message: ChatMessage) => ChatMessage) => {
      const id = activeAssistantId.current
      if (!id) return
      setMessages((current) =>
        current.map((message) => (message.id === id ? updater(message) : message))
      )
    },
    []
  )

  const run = useCallback(
    (text: string, targetConversationId: string | null) => {
      setError(null)
      setRetryable(false)
      receivedText.current = false

      const assistantId = localId("assistant")
      activeAssistantId.current = assistantId

      // Exactly one assistant message is created up front and appended to.
      // Creating one per delta would produce a message per token.
      setMessages((current) => [
        ...current,
        { id: assistantId, role: "assistant", content: "", status: "streaming" },
      ])

      let streamConversationId = targetConversationId

      void stream.start(
        { message: text, conversationId: targetConversationId },
        {
          onConversation: (id) => {
            streamConversationId = id
            if (id !== targetConversationId) {
              setConversationId(id)
              onConversationCreated?.(id)
            }
          },
          onStatus: () => {
            // Purely a label for a slower-than-usual turn. It says what the
            // user is waiting for, not what the backend is doing.
            updateAssistant((message) => ({ ...message, preparing: true }))
          },
          onDelta: (delta) => {
            receivedText.current = true
            updateAssistant((message) => ({
              ...message,
              content: message.content + delta,
              // The answer has started; the waiting label has done its job.
              preparing: false,
            }))
          },
          onMemory: (action, success) => {
            updateAssistant((message) => ({
              ...message,
              memoryAction: { action, success },
            }))
          },
          onDone: (messageId, id) => {
            updateAssistant((message) => ({
              ...message,
              status: "complete",
              serverMessageId: messageId,
            }))
            activeAssistantId.current = null
            onTurnComplete?.(id)
          },
          onCancelled: () => {
            // Keep whatever arrived; mark it as stopped rather than pretending
            // the server sent a successful `done`.
            updateAssistant((message) => ({ ...message, status: "stopped" }))
            activeAssistantId.current = null
            if (streamConversationId) onTurnComplete?.(streamConversationId)
          },
          onError: (streamError) => {
            setError(streamError)
            const partial = receivedText.current
            if (partial) {
              updateAssistant((message) => ({ ...message, status: "failed" }))
            } else {
              // Nothing was generated, so drop the empty placeholder.
              const id = activeAssistantId.current
              setMessages((current) => current.filter((message) => message.id !== id))
            }
            activeAssistantId.current = null
            // Retrying is only safe when the turn produced no output at all;
            // otherwise part of it may already be persisted and a resend would
            // create a duplicate turn.
            setRetryable(!partial && streamError.code !== ERROR_CODES.quotaExceeded)
          },
        }
      )
    },
    [onConversationCreated, onTurnComplete, stream, updateAssistant]
  )

  const sendMessage = useCallback(
    (text: string) => {
      const trimmed = text.trim()
      // An empty message is never sent, whatever the composer does.
      if (!trimmed || stream.isActive) return

      lastUserText.current = trimmed
      setMessages((current) => [
        ...current,
        { id: localId("user"), role: "user", content: trimmed, status: "complete" },
      ])
      run(trimmed, conversationId)
    },
    [conversationId, run, stream.isActive]
  )

  const retry = useCallback(() => {
    const text = lastUserText.current
    if (!text || stream.isActive) return
    // The user message is already in the list; only the assistant turn is
    // re-run, so no duplicate user turn appears.
    run(text, conversationId)
  }, [conversationId, run, stream.isActive])

  return {
    messages,
    conversationId,
    status: stream.status,
    isStreaming: stream.isActive,
    error,
    sendMessage,
    stopGeneration: stream.stop,
    retry: retryable ? retry : null,
    dismissError: () => setError(null),
    setMessages,
  }
}
