"use client"

import { useMemo, useState } from "react"
import Link from "next/link"
import { usePathname, useRouter } from "next/navigation"
import { Brain, PenSquare, Settings, User } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { BhishmaWordmark } from "@/components/brand"
import { ConversationItem } from "./conversation-item"
import { ConversationDetailsDialog } from "./conversation-details"
import {
  DeleteConversationDialog,
  RenameConversationDialog,
} from "./conversation-dialogs"
import { useConversations } from "@/hooks/use-conversations"
import { groupByDate } from "@/lib/utils/dates"
import { cn } from "@/lib/utils"
import type { Conversation } from "@/types/api"

const NAV_LINKS = [
  { href: "/memories", label: "Memories", Icon: Brain },
  { href: "/profile", label: "Profile", Icon: User },
  { href: "/settings", label: "Settings", Icon: Settings },
]

/**
 * Conversation list plus the secondary destinations.
 *
 * `onNavigate` is supplied only by the mobile drawer, which closes itself when
 * a link is followed.
 */
export function Sidebar({ onNavigate }: { onNavigate?: () => void }) {
  const pathname = usePathname()
  const router = useRouter()
  const { conversations, loading, error, hasMore, loadMore, rename, remove } =
    useConversations()

  const [renaming, setRenaming] = useState<Conversation | null>(null)
  const [deleting, setDeleting] = useState<Conversation | null>(null)
  const [inspecting, setInspecting] = useState<Conversation | null>(null)

  // Grouping is presentation, so it happens here rather than in the API.
  const groups = useMemo(
    () => groupByDate(conversations, (item) => item.updated_at),
    [conversations]
  )

  const activeId = pathname?.startsWith("/chat/") ? pathname.slice("/chat/".length) : null

  async function handleDelete(id: string) {
    await remove(id)
    // Deleting the conversation you are reading must not leave a dead route.
    if (activeId === id) router.push("/chat")
  }

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between gap-2 px-3 py-3">
        <Link
          href="/chat"
          onClick={onNavigate}
          className="rounded-md px-1 py-0.5 text-[0.95rem] focus-visible:ring-2 focus-visible:ring-sidebar-ring focus-visible:outline-none"
        >
          <BhishmaWordmark />
        </Link>
      </div>

      <div className="px-3 pb-2">
        <Button
          variant="outline"
          className="h-9 w-full justify-start gap-2"
          onClick={() => {
            onNavigate?.()
            // Lazily created: the conversation exists only once a message is sent.
            router.push("/chat")
          }}
        >
          <PenSquare aria-hidden="true" />
          New chat
        </Button>
      </div>

      <nav aria-label="Conversations" className="min-h-0 flex-1 overflow-y-auto px-3 py-1">
        {loading && <ConversationSkeleton />}

        {!loading && error && (
          <p className="px-1 py-4 text-sm text-muted-foreground">
            {error.isNetworkError
              ? "Can't connect to Bhishma's server."
              : "Conversations couldn't be loaded."}
          </p>
        )}

        {!loading && !error && conversations.length === 0 && (
          <p className="px-1 py-4 text-sm text-muted-foreground">No conversations yet.</p>
        )}

        {groups.map((group) => (
          <section key={group.label} className="mb-3">
            <h2 className="px-1.5 py-1 text-xs font-medium text-muted-foreground">
              {group.label}
            </h2>
            <ul className="space-y-0.5">
              {group.items.map((conversation) => (
                <li key={conversation.id}>
                  <ConversationItem
                    conversation={conversation}
                    active={conversation.id === activeId}
                    onSelect={onNavigate}
                    onRename={setRenaming}
                    onDelete={setDeleting}
                    onShowDetails={setInspecting}
                  />
                </li>
              ))}
            </ul>
          </section>
        ))}

        {hasMore && (
          <Button variant="ghost" size="sm" className="w-full" onClick={() => void loadMore()}>
            Load more
          </Button>
        )}
      </nav>

      <div className="border-t border-sidebar-border p-2">
        <ul className="space-y-0.5">
          {NAV_LINKS.map(({ href, label, Icon }) => {
            const active = pathname === href
            return (
              <li key={href}>
                <Link
                  href={href}
                  onClick={onNavigate}
                  aria-current={active ? "page" : undefined}
                  className={cn(
                    "flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm transition-colors",
                    "focus-visible:ring-2 focus-visible:ring-sidebar-ring focus-visible:outline-none",
                    active
                      ? "bg-sidebar-accent font-medium text-sidebar-accent-foreground"
                      : "text-sidebar-foreground hover:bg-sidebar-accent/60"
                  )}
                >
                  <Icon className="size-4" aria-hidden="true" />
                  {label}
                </Link>
              </li>
            )
          })}
        </ul>
      </div>

      <RenameConversationDialog
        conversation={renaming}
        onClose={() => setRenaming(null)}
        onRename={rename}
      />
      <ConversationDetailsDialog
        conversation={inspecting}
        onClose={() => setInspecting(null)}
      />
      <DeleteConversationDialog
        conversation={deleting}
        onClose={() => setDeleting(null)}
        onDelete={handleDelete}
      />
    </div>
  )
}

function ConversationSkeleton() {
  return (
    <div className="space-y-2 py-2" aria-hidden="true">
      {[...Array(6)].map((_, index) => (
        <Skeleton key={index} className="h-8 w-full rounded-lg" />
      ))}
    </div>
  )
}
