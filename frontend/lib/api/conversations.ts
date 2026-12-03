import { apiRequest, apiVoid } from "./client"
import type {
  Conversation,
  ConversationContext,
  ConversationDetail,
  Page,
} from "@/types/api"

/** A personal assistant does not need thousands of conversations at once. */
export const CONVERSATION_PAGE_SIZE = 20

export function listConversations(
  options: { limit?: number; offset?: number; signal?: AbortSignal } = {}
): Promise<Page<Conversation>> {
  return apiRequest<Page<Conversation>>("/conversations", {
    query: {
      limit: options.limit ?? CONVERSATION_PAGE_SIZE,
      offset: options.offset ?? 0,
    },
    signal: options.signal,
  })
}

export function getConversation(
  id: string,
  signal?: AbortSignal
): Promise<ConversationDetail> {
  return apiRequest<ConversationDetail>(`/conversations/${id}`, { signal })
}

/** Renaming is a plain database write: it costs no model request. */
export function renameConversation(id: string, title: string): Promise<Conversation> {
  return apiRequest<Conversation>(`/conversations/${id}`, {
    method: "PATCH",
    body: { title },
  })
}

/**
 * Deletes the conversation and its messages. Long-term memories learned during
 * it survive — the confirmation dialog says so explicitly.
 */
export function deleteConversation(id: string): Promise<void> {
  return apiVoid(`/conversations/${id}`, { method: "DELETE" })
}

/**
 * What Bhishma carries forward in this conversation.
 *
 * A plain read of stored rows: it costs no model request, and asking for it
 * never causes a conversation to be summarised.
 */
export function getConversationContext(
  id: string,
  signal?: AbortSignal
): Promise<ConversationContext> {
  return apiRequest<ConversationContext>(`/conversations/${id}/context`, { signal })
}
