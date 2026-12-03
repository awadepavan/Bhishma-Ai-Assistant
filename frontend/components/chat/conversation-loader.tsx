"use client"

import { useEffect, useState } from "react"
import Link from "next/link"
import { ChatView } from "./chat-view"
import { PageHeader } from "@/components/layout/page-header"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { BhishmaApiError, getConversation, toApiError } from "@/lib/api"
import type { ConversationDetail } from "@/types/api"

/**
 * Loads an existing conversation before handing it to `ChatView`.
 *
 * The backend is the source of truth, so a refresh or a direct link to
 * `/chat/{id}` reloads the history from the API rather than relying on any
 * in-memory state that a full page load would not have.
 */
export function ConversationLoader({ conversationId }: { conversationId: string }) {
  const [conversation, setConversation] = useState<ConversationDetail | null>(null)
  const [error, setError] = useState<BhishmaApiError | null>(null)
  const [loading, setLoading] = useState(true)
  const [reloadToken, setReloadToken] = useState(0)

  // The fetch lives inside the effect, and `reloadToken` re-runs it. That
  // keeps one code path for the initial load and for Retry, with no state
  // written synchronously when the effect mounts.
  useEffect(() => {
    const controller = new AbortController()
    let cancelled = false

    async function run() {
      try {
        const detail = await getConversation(conversationId, controller.signal)
        if (cancelled) return
        setConversation(detail)
        setError(null)
      } catch (caught) {
        const apiError = toApiError(caught)
        // An aborted request means this view is unmounting, not a failure.
        if (cancelled || apiError.code === "aborted") return
        setError(apiError)
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    void run()
    return () => {
      cancelled = true
      controller.abort()
    }
  }, [conversationId, reloadToken])

  /** Retry is a user action, so showing the loading state here is safe. */
  function retry() {
    setLoading(true)
    setError(null)
    setReloadToken((token) => token + 1)
  }

  if (loading) return <ConversationSkeleton />

  if (error) {
    return (
      <>
        <PageHeader title="Bhishma" />
        <div className="flex flex-1 items-center justify-center px-6 py-10">
          <div className="max-w-sm text-center">
            {error.isNotFound ? (
              <>
                <h2 className="text-base font-semibold">
                  This conversation could not be found.
                </h2>
                <p className="mt-1.5 text-sm text-muted-foreground">
                  It may have been deleted. Anything Bhishma learned from it is
                  still remembered.
                </p>
                <Button className="mt-5" render={<Link href="/chat" />}>
                  Start a new chat
                </Button>
              </>
            ) : (
              <>
                <h2 className="text-base font-semibold">
                  {error.isNetworkError
                    ? "Can't connect to Bhishma's server."
                    : error.message}
                </h2>
                <p className="mt-1.5 text-sm text-muted-foreground">
                  The conversation couldn&apos;t be loaded.
                </p>
                <Button variant="outline" className="mt-5" onClick={retry}>
                  Retry
                </Button>
              </>
            )}
          </div>
        </div>
      </>
    )
  }

  return (
    <ChatView
      // Remounting on id change is what stops one conversation's streaming
      // state leaking into another.
      key={conversationId}
      conversationId={conversationId}
      initialMessages={conversation?.messages}
      initialTitle={conversation?.title ?? null}
    />
  )
}

/**
 * Message-shaped placeholders rather than a centred spinner: the layout is
 * already roughly right when the content lands, so nothing jumps.
 */
function ConversationSkeleton() {
  return (
    <>
      <PageHeader title={<Skeleton className="h-4 w-40" />} showNewChat />
      <div className="min-h-0 flex-1 overflow-hidden">
        <div className="mx-auto w-full max-w-(--reading-width) space-y-6 px-4 py-6">
          <div className="flex justify-end">
            <Skeleton className="h-10 w-56 rounded-2xl" />
          </div>
          <div className="flex gap-3">
            <Skeleton className="size-7 shrink-0 rounded-lg" />
            <div className="flex-1 space-y-2">
              <Skeleton className="h-4 w-full" />
              <Skeleton className="h-4 w-11/12" />
              <Skeleton className="h-4 w-3/4" />
            </div>
          </div>
        </div>
      </div>
    </>
  )
}
