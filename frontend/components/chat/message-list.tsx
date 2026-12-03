"use client"

import { ArrowDown } from "lucide-react"
import { Button } from "@/components/ui/button"
import { ChatMessageRow } from "./chat-message"
import { EmptyChatState } from "./empty-state"
import { useAutoScroll } from "@/hooks/use-auto-scroll"
import type { ChatMessage } from "@/types/chat"
import type { ReactNode } from "react"

interface MessageListProps {
  messages: ChatMessage[]
  onSuggestion: (prompt: string) => void
  /** Rendered under the last message: errors, retry, and similar. */
  footer?: ReactNode
}

export function MessageList({ messages, onSuggestion, footer }: MessageListProps) {
  // Following is keyed on the last message's length, so it also tracks a
  // message growing during streaming, not only new messages arriving.
  const lastLength = messages.at(-1)?.content.length ?? 0
  const { containerRef, atBottom, scrollToBottom, handleScroll } =
    useAutoScroll<HTMLDivElement>(`${messages.length}:${lastLength}`)

  return (
    <div className="relative min-h-0 flex-1">
      <div
        ref={containerRef}
        onScroll={handleScroll}
        className="h-full overflow-y-auto overscroll-contain"
      >
        {messages.length === 0 ? (
          <div className="flex min-h-full flex-col">
            <EmptyChatState onSelect={onSuggestion} />
          </div>
        ) : (
          <div
            // A live region so a screen reader hears the answer arrive rather
            // than having to go looking for it.
            aria-live="polite"
            aria-relevant="additions text"
            className="mx-auto w-full max-w-(--reading-width) space-y-6 px-4 py-6"
          >
            {messages.map((message) => (
              <ChatMessageRow key={message.id} message={message} />
            ))}
            {footer}
          </div>
        )}
      </div>

      {!atBottom && messages.length > 0 && (
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={() => scrollToBottom()}
          className="absolute bottom-4 left-1/2 -translate-x-1/2 gap-1.5 shadow-sm"
        >
          <ArrowDown aria-hidden="true" />
          Jump to latest
        </Button>
      )}
    </div>
  )
}
