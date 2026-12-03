"use client"

import { BrainCircuit } from "lucide-react"

/** Friendly wording for the backend's coarse action names. */
const ACTION_LABELS: Record<string, string> = {
  remember: "Saved to memory",
  add: "Saved to memory",
  update: "Memory updated",
  correct: "Memory updated",
  forget: "Memory removed",
  delete: "Memory removed",
  duplicate: "Already in memory",
  ignore: "Nothing new to remember",
}

/**
 * A quiet footnote on the response that caused it — not a toast.
 *
 * Automatic memory saves happen often; interrupting the conversation with a
 * notification each time would make the feature feel intrusive rather than
 * dependable. Raw event JSON is never shown.
 */
export function MemoryIndicator({
  action,
  success,
}: {
  action: string
  success: boolean
}) {
  if (!success) return null
  const label = ACTION_LABELS[action] ?? "Memory updated"

  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
      <BrainCircuit className="size-3.5 text-primary" aria-hidden="true" />
      {label}
    </span>
  )
}
