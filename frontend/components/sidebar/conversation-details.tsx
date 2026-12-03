"use client"

/**
 * What Bhishma carries forward in a long conversation.
 *
 * This is an inspection surface, not part of the chat. The message timeline
 * still shows every message exactly as it was sent — nothing here replaces or
 * hides raw history, and the chat screen has no idea this exists.
 *
 * It is worth having because the alternative is trusting summarisation
 * blindly. When Bhishma answers a question about something said two hundred
 * messages ago, this is where you find out whether it actually remembered or
 * merely guessed well.
 */

import { useEffect, useState } from "react"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { Skeleton } from "@/components/ui/skeleton"
import { getConversationContext, toApiError } from "@/lib/api"
import type { Conversation, ConversationContext, ConversationDecision } from "@/types/api"

interface ConversationDetailsDialogProps {
  conversation: Conversation | null
  onClose: () => void
}

export function ConversationDetailsDialog({
  conversation,
  onClose,
}: ConversationDetailsDialogProps) {
  return (
    <Dialog open={conversation !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[80vh] overflow-y-auto sm:max-w-xl">
        {/* Keyed and mounted only while open, so reopening a different
            conversation never shows the previous one's details. */}
        {conversation && (
          <ConversationDetails key={conversation.id} conversation={conversation} />
        )}
      </DialogContent>
    </Dialog>
  )
}

function ConversationDetails({ conversation }: { conversation: Conversation }) {
  const [context, setContext] = useState<ConversationContext | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  // The fetch lives inside the effect so nothing is written synchronously on
  // mount; the abort controller covers the dialog being closed mid-request.
  useEffect(() => {
    const controller = new AbortController()
    let cancelled = false

    async function run() {
      try {
        const loaded = await getConversationContext(conversation.id, controller.signal)
        if (cancelled) return
        setContext(loaded)
        setError(null)
      } catch (caught) {
        const apiError = toApiError(caught)
        if (cancelled || apiError.code === "aborted") return
        setError(
          apiError.isNetworkError
            ? "Can't connect to Bhishma's server."
            : "These details couldn't be loaded."
        )
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    void run()
    return () => {
      cancelled = true
      controller.abort()
    }
  }, [conversation.id])

  return (
    <>
      <DialogHeader>
        <DialogTitle>Conversation details</DialogTitle>
        <DialogDescription>
          What Bhishma keeps in mind while continuing this chat. Every message is
          still stored in full.
        </DialogDescription>
      </DialogHeader>

      {loading && (
        <div className="space-y-3 py-2" aria-hidden="true">
          <Skeleton className="h-4 w-2/3" />
          <Skeleton className="h-16 w-full" />
          <Skeleton className="h-4 w-1/2" />
        </div>
      )}

      {!loading && error && <p className="py-2 text-sm text-muted-foreground">{error}</p>}

      {!loading && !error && context && <Details context={context} />}
    </>
  )
}

function Details({ context }: { context: ConversationContext }) {
  const { summary } = context

  if (!summary) {
    return (
      <div className="space-y-2 py-2 text-sm text-muted-foreground">
        <p>
          This conversation is short enough that Bhishma still reads all of it
          directly, so there is nothing summarised yet.
        </p>
        <p>
          {context.message_count === 1
            ? "1 message stored."
            : `${context.message_count} messages stored.`}
        </p>
      </div>
    )
  }

  return (
    <div className="space-y-5 py-1 text-sm">
      {summary.current_goal && (
        <Section title="Working on">
          <p className="text-foreground">{summary.current_goal}</p>
        </Section>
      )}

      {summary.overview && (
        <Section title="So far">
          <p className="text-muted-foreground">{summary.overview}</p>
        </Section>
      )}

      <DecisionList decisions={summary.decisions} />

      <BulletSection title="Ground rules" items={summary.constraints} />
      <BulletSection title="Details worth keeping" items={summary.important_facts} />
      <BulletSection title="Still open" items={summary.unresolved_items} />
      <BulletSection title="Noted in this chat" items={context.facts} />

      <p className="border-t pt-3 text-xs text-muted-foreground">
        Bhishma has condensed the earlier part of this chat and reads the most
        recent messages in full. Nothing has been deleted.
      </p>
    </div>
  )
}

/**
 * Decisions, split by whether they still stand.
 *
 * The split is the point. Showing "JWT" and "server sessions" in one list
 * would be actively misleading about what was chosen, and dropping the
 * rejected one loses the reason not to propose it again.
 */
function DecisionList({ decisions }: { decisions: ConversationDecision[] }) {
  if (decisions.length === 0) return null

  const settled = decisions.filter((item) => item.state === "decided")
  const rejected = decisions.filter((item) => item.state === "rejected")
  const open = decisions.filter(
    (item) => item.state === "considered" || item.state === "proposed"
  )

  return (
    <>
      <BulletSection title="Decided" items={settled.map((item) => item.subject)} />
      <BulletSection title="Being weighed up" items={open.map((item) => item.subject)} />
      <BulletSection title="Ruled out" items={rejected.map((item) => item.subject)} />
    </>
  )
}

function BulletSection({ title, items }: { title: string; items: string[] }) {
  if (items.length === 0) return null
  return (
    <Section title={title}>
      <ul className="space-y-1 text-foreground">
        {items.map((item) => (
          <li key={item} className="flex gap-2">
            <span aria-hidden="true" className="text-muted-foreground">
              &bull;
            </span>
            <span className="min-w-0 break-words">{item}</span>
          </li>
        ))}
      </ul>
    </Section>
  )
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section>
      <h3 className="mb-1.5 text-xs font-medium tracking-wide text-muted-foreground uppercase">
        {title}
      </h3>
      {children}
    </section>
  )
}
