"use client"

import { useCallback, useEffect } from "react"
import { MessageList } from "./message-list"
import { Composer } from "./composer"
import { ErrorNotice } from "./error-notice"
import { PageHeader } from "@/components/layout/page-header"
import { useChat } from "@/hooks/use-chat"
import { useConversations } from "@/hooks/use-conversations"
import type { ApiMessage } from "@/types/api"

interface ChatViewProps {
  conversationId?: string | null
  initialMessages?: ApiMessage[]
  initialTitle?: string | null
}

/**
 * One chat screen, used by both `/chat` and `/chat/{id}`.
 *
 * A new conversation is created lazily by the first message. When the backend
 * reports its id, the URL is rewritten with `history.replaceState` rather than
 * a router navigation — a navigation would remount this component and discard
 * the reply currently streaming into it.
 */
export function ChatView({ conversationId, initialMessages, initialTitle }: ChatViewProps) {
  const { conversations, refresh } = useConversations()

  const handleConversationCreated = useCallback(
    (id: string) => {
      window.history.replaceState(null, "", `/chat/${id}`)
    },
    []
  )

  const handleTurnComplete = useCallback(() => {
    // The sidebar needs the new title and updated_at. This is a plain database
    // read on the backend and costs no model request.
    void refresh()
  }, [refresh])

  const chat = useChat({
    initialConversationId: conversationId ?? null,
    initialMessages,
    onConversationCreated: handleConversationCreated,
    onTurnComplete: handleTurnComplete,
  })

  const { sendMessage, conversationId: activeId } = chat

  // The backend derives a title from the first message. Rather than fetch it
  // separately, derive it from the sidebar list that a completed turn already
  // refreshes — no mirrored state to fall out of sync.
  const title =
    (activeId ? conversations.find((item) => item.id === activeId)?.title : null) ??
    initialTitle ??
    null

  useEffect(() => {
    // Set here rather than through `metadata`, because the title is only known
    // once the conversation has been loaded or created on the client.
    document.title = title ? `${title} — Bhishma` : "Bhishma"
  }, [title])

  return (
    <>
      <PageHeader title={title ?? "Bhishma"} showNewChat />

      <MessageList
        messages={chat.messages}
        onSuggestion={(prompt) => sendMessage(prompt)}
        footer={
          chat.error ? <ErrorNotice error={chat.error} onRetry={chat.retry} /> : null
        }
      />

      <Composer
        onSend={sendMessage}
        onStop={chat.stopGeneration}
        streaming={chat.isStreaming}
      />
    </>
  )
}
