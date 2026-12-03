"use client"

/**
 * Shared conversation list.
 *
 * Lives above the sidebar and the chat view so a turn started in the chat can
 * update the sidebar without either component knowing about the other. The
 * context value changes only when the list actually changes — never per
 * streaming delta, which would re-render the sidebar on every token.
 */

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react"
import {
  BhishmaApiError,
  CONVERSATION_PAGE_SIZE,
  deleteConversation,
  listConversations,
  renameConversation,
  toApiError,
} from "@/lib/api"
import type { Conversation } from "@/types/api"

interface ConversationsState {
  conversations: Conversation[]
  total: number
  loading: boolean
  error: BhishmaApiError | null
  hasMore: boolean
  refresh: () => Promise<void>
  loadMore: () => Promise<void>
  rename: (id: string, title: string) => Promise<void>
  remove: (id: string) => Promise<void>
}

const ConversationsContext = createContext<ConversationsState | null>(null)

export function ConversationsProvider({ children }: { children: ReactNode }) {
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<BhishmaApiError | null>(null)
  const loadedRef = useRef(false)

  const load = useCallback(async (limit: number) => {
    setError(null)
    try {
      const page = await listConversations({ limit })
      setConversations(page.items)
      setTotal(page.total)
    } catch (caught) {
      setError(toApiError(caught))
    } finally {
      setLoading(false)
    }
  }, [])

  const refresh = useCallback(async () => {
    // Keep whatever page size is already on screen so a refresh after a turn
    // does not collapse a list the user expanded.
    await load(Math.max(conversations.length, CONVERSATION_PAGE_SIZE))
  }, [conversations.length, load])

  const loadMore = useCallback(async () => {
    await load(conversations.length + CONVERSATION_PAGE_SIZE)
  }, [conversations.length, load])

  useEffect(() => {
    // React 18 strict mode mounts twice in development; fetch once.
    if (loadedRef.current) return
    loadedRef.current = true
    void load(CONVERSATION_PAGE_SIZE)
  }, [load])

  const rename = useCallback(async (id: string, title: string) => {
    const updated = await renameConversation(id, title)
    // Applied only after the API confirms, which keeps the list truthful
    // without any rollback machinery.
    setConversations((current) =>
      current.map((item) => (item.id === id ? { ...item, ...updated } : item))
    )
  }, [])

  const remove = useCallback(async (id: string) => {
    await deleteConversation(id)
    setConversations((current) => current.filter((item) => item.id !== id))
    setTotal((current) => Math.max(0, current - 1))
  }, [])

  const value = useMemo<ConversationsState>(
    () => ({
      conversations,
      total,
      loading,
      error,
      hasMore: conversations.length < total,
      refresh,
      loadMore,
      rename,
      remove,
    }),
    [conversations, total, loading, error, refresh, loadMore, rename, remove]
  )

  return (
    <ConversationsContext.Provider value={value}>{children}</ConversationsContext.Provider>
  )
}

export function useConversations(): ConversationsState {
  const context = useContext(ConversationsContext)
  if (!context) {
    throw new Error("useConversations must be used inside a ConversationsProvider")
  }
  return context
}
