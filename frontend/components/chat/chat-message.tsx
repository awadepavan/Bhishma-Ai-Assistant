"use client"

import { memo } from "react"
import { Markdown } from "./markdown"
import { CopyButton } from "./copy-button"
import { MemoryIndicator } from "./memory-indicator"
import { ThinkingIndicator } from "./thinking-indicator"
import { BhishmaMark } from "@/components/brand"
import type { ChatMessage as ChatMessageModel } from "@/types/chat"

/**
 * The user's turn.
 *
 * A soft-tinted block rather than a card: readable, and visually subordinate
 * to the answer it prompted. User text is rendered as plain text — Markdown in
 * a question is almost always literal.
 */
export const UserMessage = memo(function UserMessage({ content }: { content: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[85%] rounded-2xl rounded-br-md bg-user-bubble px-4 py-2.5 text-[0.9375rem] leading-relaxed whitespace-pre-wrap text-user-bubble-foreground">
        {content}
      </div>
    </div>
  )
})


export const AssistantMessage = memo(function AssistantMessage({
  message,
}: {
  message: ChatMessageModel
}) {
  const streaming = message.status === "streaming"
  const stopped = message.status === "stopped"

  return (
    <div className="flex gap-3">
      <div
        aria-hidden="true"
        className="mt-0.5 flex size-7 shrink-0 items-center justify-center rounded-lg bg-accent text-accent-foreground"
      >
        <BhishmaMark className="size-4" />
      </div>

      <div className="min-w-0 flex-1">
        {message.content ? (
          <Markdown content={message.content} />
        ) : (
          streaming && (
            <p className="bhishma-prose text-muted-foreground">
              <span className="sr-only">
                {message.preparing
                  ? "Bhishma is catching up on this conversation"
                  : "Bhishma is responding"}
              </span>
              <ThinkingIndicator preparing={message.preparing} />
            </p>
          )
        )}

        {stopped && (
          <p className="mt-1.5 text-xs text-muted-foreground">Stopped by you.</p>
        )}

        {/* The footer appears only once the turn has settled, so actions do
            not flicker in and out during streaming. */}
        {!streaming && message.content && (
          <div className="mt-1.5 flex min-h-7 items-center gap-3">
            <CopyButton
              text={message.content}
              label="Copy response"
              className="opacity-100 transition-opacity sm:opacity-0 sm:group-hover/message:opacity-100 sm:focus-visible:opacity-100"
            />
            {message.memoryAction && (
              <MemoryIndicator
                action={message.memoryAction.action}
                success={message.memoryAction.success}
              />
            )}
          </div>
        )}
      </div>
    </div>
  )
})

export const ChatMessageRow = memo(function ChatMessageRow({
  message,
}: {
  message: ChatMessageModel
}) {
  return (
    <div className="group/message">
      {message.role === "user" ? (
        <UserMessage content={message.content} />
      ) : (
        <AssistantMessage message={message} />
      )}
    </div>
  )
})
