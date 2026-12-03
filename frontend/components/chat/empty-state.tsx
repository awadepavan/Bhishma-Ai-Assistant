"use client"

import { BhishmaMark } from "@/components/brand"

const SUGGESTIONS = [
  "What do you remember about me?",
  "What am I currently learning?",
  "What projects am I working on?",
  "Help me understand a concept.",
]

/**
 * The welcome state for a conversation that has not started.
 *
 * Four suggestions, no cards, no feature tour. The prompts are chosen to teach
 * what makes Bhishma different — that it remembers — rather than to fill space.
 */
export function EmptyChatState({ onSelect }: { onSelect: (prompt: string) => void }) {
  return (
    <div className="mx-auto flex w-full max-w-(--reading-width) flex-1 flex-col items-center justify-center px-4 py-10 text-center">
      <BhishmaMark className="size-8 text-primary" />
      <h2 className="mt-4 text-xl font-semibold tracking-tight">Bhishma</h2>
      <p className="mt-1.5 text-sm text-muted-foreground">
        Your personal AI assistant. Ask me anything.
      </p>

      <ul className="mt-8 grid w-full gap-2 sm:grid-cols-2">
        {SUGGESTIONS.map((prompt) => (
          <li key={prompt}>
            <button
              type="button"
              onClick={() => onSelect(prompt)}
              className="w-full rounded-xl border border-border bg-card px-3.5 py-3 text-left text-sm text-muted-foreground transition-colors hover:border-ring/40 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
            >
              {prompt}
            </button>
          </li>
        ))}
      </ul>
    </div>
  )
}
