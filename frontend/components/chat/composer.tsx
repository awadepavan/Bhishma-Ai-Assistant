"use client"

import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react"
import { ArrowUp, Square } from "lucide-react"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"

const MAX_HEIGHT = 200

interface ComposerProps {
  onSend: (text: string) => void
  onStop: () => void
  streaming: boolean
  disabled?: boolean
  placeholder?: string
}

/**
 * The message input.
 *
 * Enter sends, Shift+Enter inserts a newline, and the field grows with its
 * content up to a fixed height before scrolling internally.
 */
export function Composer({
  onSend,
  onStop,
  streaming,
  disabled = false,
  placeholder = "Ask Bhishma anything…",
}: ComposerProps) {
  const [value, setValue] = useState("")
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  const resize = useCallback(() => {
    const textarea = textareaRef.current
    if (!textarea) return
    // Reset first, or the height only ever ratchets upward.
    textarea.style.height = "auto"
    textarea.style.height = `${Math.min(textarea.scrollHeight, MAX_HEIGHT)}px`
  }, [])

  useEffect(resize, [value, resize])

  const canSend = value.trim().length > 0 && !streaming && !disabled

  function submit() {
    if (!canSend) return
    onSend(value)
    // Cleared only once the message is accepted, so nothing is lost if the
    // send is refused.
    setValue("")
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    // `isComposing` guards IME input, where Enter confirms a candidate.
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      submit()
    }
  }

  return (
    <div className="border-t border-border bg-background px-3 pt-3 pb-3 sm:px-4 sm:pb-4">
      <form
        onSubmit={(event) => {
          event.preventDefault()
          submit()
        }}
        className="mx-auto w-full max-w-(--reading-width)"
      >
        <div
          className={cn(
            "flex items-end gap-2 rounded-2xl border border-border bg-card p-2 transition-colors",
            "focus-within:border-ring focus-within:ring-3 focus-within:ring-ring/25"
          )}
        >
          <label htmlFor="composer" className="sr-only">
            Message Bhishma
          </label>
          <textarea
            id="composer"
            ref={textareaRef}
            rows={1}
            value={value}
            disabled={disabled}
            placeholder={placeholder}
            onChange={(event) => setValue(event.target.value)}
            onKeyDown={handleKeyDown}
            className="max-h-[200px] min-h-9 flex-1 resize-none bg-transparent px-2 py-1.5 text-[0.9375rem] leading-relaxed outline-none placeholder:text-muted-foreground disabled:opacity-60"
          />

          {streaming ? (
            <Button
              type="button"
              size="icon"
              variant="secondary"
              aria-label="Stop generating"
              onClick={onStop}
            >
              <Square className="size-3.5 fill-current" aria-hidden="true" />
            </Button>
          ) : (
            <Button type="submit" size="icon" disabled={!canSend} aria-label="Send message">
              <ArrowUp aria-hidden="true" />
            </Button>
          )}
        </div>

        <p className="mt-2 text-center text-[0.6875rem] text-muted-foreground">
          Enter to send, Shift + Enter for a new line.
        </p>
      </form>
    </div>
  )
}
