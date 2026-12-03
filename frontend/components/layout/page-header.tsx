"use client"

import { useRouter } from "next/navigation"
import { Menu, PenSquare } from "lucide-react"
import { Button } from "@/components/ui/button"
import { useShell } from "./app-shell"
import { cn } from "@/lib/utils"
import type { ReactNode } from "react"

interface PageHeaderProps {
  title: ReactNode
  /** Shows the "new chat" action; only the chat screens need it. */
  showNewChat?: boolean
  className?: string
}

/**
 * A deliberately short header.
 *
 * Vertical space belongs to the conversation, so this is one line: a menu
 * button on small screens, the title, and at most one action.
 */
export function PageHeader({ title, showNewChat = false, className }: PageHeaderProps) {
  const { openSidebar } = useShell()
  const router = useRouter()

  return (
    <header
      className={cn(
        "flex h-13 shrink-0 items-center gap-2 border-b border-border bg-background/85 px-2 backdrop-blur-sm sm:px-4",
        className
      )}
    >
      <Button
        variant="ghost"
        size="icon"
        className="md:hidden"
        aria-label="Open navigation"
        onClick={openSidebar}
      >
        <Menu aria-hidden="true" />
      </Button>

      <h1 className="min-w-0 flex-1 truncate text-sm font-medium">{title}</h1>

      {showNewChat && (
        <Button
          variant="ghost"
          size="icon"
          className="md:hidden"
          aria-label="New chat"
          onClick={() => router.push("/chat")}
        >
          <PenSquare aria-hidden="true" />
        </Button>
      )}
    </header>
  )
}
