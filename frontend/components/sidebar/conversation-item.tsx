"use client"

import Link from "next/link"
import { Info, MoreHorizontal, Pencil, Trash2 } from "lucide-react"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import type { Conversation } from "@/types/api"

interface ConversationItemProps {
  conversation: Conversation
  active: boolean
  onSelect?: () => void
  onRename: (conversation: Conversation) => void
  onDelete: (conversation: Conversation) => void
  onShowDetails: (conversation: Conversation) => void
}

/**
 * One sidebar row.
 *
 * Rename and delete live in a menu rather than as always-visible buttons — but
 * the trigger is a real focusable button, so the actions are reachable by
 * keyboard and on touch, not only on hover.
 */
export function ConversationItem({
  conversation,
  active,
  onSelect,
  onRename,
  onDelete,
  onShowDetails,
}: ConversationItemProps) {
  return (
    <div
      className={cn(
        "group/item relative flex items-center rounded-lg transition-colors",
        active ? "bg-sidebar-accent" : "hover:bg-sidebar-accent/60"
      )}
    >
      <Link
        href={`/chat/${conversation.id}`}
        onClick={onSelect}
        aria-current={active ? "page" : undefined}
        // The full title is available to assistive tech and on hover, while
        // the visible text stays inside the fixed sidebar width.
        title={conversation.title}
        className={cn(
          "min-w-0 flex-1 truncate rounded-lg py-2 pr-8 pl-2.5 text-sm",
          "focus-visible:ring-2 focus-visible:ring-sidebar-ring focus-visible:outline-none",
          active ? "font-medium text-sidebar-accent-foreground" : "text-sidebar-foreground"
        )}
      >
        {conversation.title}
      </Link>

      <DropdownMenu>
        <DropdownMenuTrigger
          render={
            <Button
              variant="ghost"
              size="icon-xs"
              aria-label={`Actions for ${conversation.title}`}
              className={cn(
                "absolute right-1.5 opacity-0 transition-opacity",
                "group-hover/item:opacity-100 focus-visible:opacity-100",
                "aria-expanded:opacity-100",
                active && "opacity-100"
              )}
            />
          }
        >
          <MoreHorizontal aria-hidden="true" />
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="w-40">
          <DropdownMenuItem onClick={() => onRename(conversation)}>
            <Pencil aria-hidden="true" />
            Rename
          </DropdownMenuItem>
          <DropdownMenuItem onClick={() => onShowDetails(conversation)}>
            <Info aria-hidden="true" />
            Details
          </DropdownMenuItem>
          <DropdownMenuItem variant="destructive" onClick={() => onDelete(conversation)}>
            <Trash2 aria-hidden="true" />
            Delete
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  )
}
