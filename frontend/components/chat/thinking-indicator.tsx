"use client"

import { useEffect, useState } from "react"

/**
 * What the user looks at between pressing send and the first token.
 *
 * Two jobs. The dots say something is happening at all; the line says how long
 * it has been happening, so a slow turn reads as slow rather than as broken.
 *
 * The lines are deliberately about *elapsed time*, which we actually know, and
 * never about machinery, which we do not. "Searching your notes" would be a
 * lie on the many turns that retrieve nothing, and a waiting state that
 * invents work is worse than one that says nothing.
 */

/**
 * Seconds since this indicator mounted.
 *
 * Mounting *is* the start of the wait, and the first token unmounts it, so
 * there is no stop condition to track and no state to reset. The clock is read
 * from `Date.now()` rather than counted, so a throttled background tab resumes
 * with the true elapsed time instead of a count of ticks it managed to run.
 */
function useElapsedSeconds(): number {
  const [elapsed, setElapsed] = useState(0)

  useEffect(() => {
    const started = Date.now()
    const id = window.setInterval(() => {
      setElapsed(Math.floor((Date.now() - started) / 1000))
    }, 1000)
    return () => window.clearInterval(id)
  }, [])

  return elapsed
}

/**
 * Nothing for the first few seconds: most turns answer inside that window, and
 * a label that flashes up and vanishes is noise rather than reassurance.
 */
export function waitingPhrase(seconds: number): string | null {
  if (seconds < 3) return null
  if (seconds < 10) return "Thinking"
  if (seconds < 25) return "Still thinking"
  return "This one is taking a while"
}

/** Three dots, rising in sequence. Still and silent under reduced motion. */
function ThinkingDots() {
  return (
    <span aria-hidden="true" className="inline-flex items-center gap-1 align-middle">
      {[0, 1, 2].map((index) => (
        <span
          key={index}
          style={{ animationDelay: `${index * 160}ms` }}
          className="size-1.5 animate-bounce rounded-full bg-foreground/40 motion-reduce:animate-none"
        />
      ))}
    </span>
  )
}

interface ThinkingIndicatorProps {
  /** The turn paused to catch up on a long conversation before answering. */
  preparing?: boolean
}

export function ThinkingIndicator({ preparing = false }: ThinkingIndicatorProps) {
  const elapsed = useElapsedSeconds()
  // The real explanation always beats the generic one. "Catching up" is
  // something we know happened; "thinking" is a stand-in for not knowing.
  const label = preparing ? "Catching up on this conversation" : waitingPhrase(elapsed)

  return (
    <span className="inline-flex items-center gap-2">
      {label && (
        <span aria-hidden="true" className="text-sm">
          {label}
        </span>
      )}
      <ThinkingDots />
    </span>
  )
}
