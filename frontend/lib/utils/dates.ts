/** Date helpers for grouping and labelling. Purely presentational. */

export type ConversationGroup = "Today" | "Yesterday" | "Previous 7 Days" | "Older"

const GROUP_ORDER: ConversationGroup[] = [
  "Today",
  "Yesterday",
  "Previous 7 Days",
  "Older",
]

function startOfDay(date: Date): number {
  return new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime()
}

/** Which sidebar bucket a timestamp belongs to, relative to `now`. */
export function groupForDate(value: string | Date, now: Date = new Date()): ConversationGroup {
  const date = typeof value === "string" ? new Date(value) : value
  if (Number.isNaN(date.getTime())) return "Older"

  const days = Math.round((startOfDay(now) - startOfDay(date)) / 86_400_000)
  if (days <= 0) return "Today"
  if (days === 1) return "Yesterday"
  if (days <= 7) return "Previous 7 Days"
  return "Older"
}

/**
 * Bucket items into ordered groups, dropping empty ones.
 *
 * Grouping is a frontend concern: the backend returns a flat list ordered by
 * `updated_at` and stays out of presentation.
 */
export function groupByDate<T>(
  items: T[],
  getDate: (item: T) => string,
  now: Date = new Date()
): { label: ConversationGroup; items: T[] }[] {
  const buckets = new Map<ConversationGroup, T[]>()
  for (const item of items) {
    const label = groupForDate(getDate(item), now)
    const existing = buckets.get(label)
    if (existing) existing.push(item)
    else buckets.set(label, [item])
  }
  return GROUP_ORDER.filter((label) => buckets.has(label)).map((label) => ({
    label,
    items: buckets.get(label)!,
  }))
}

export function formatDate(value: string): string {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return ""
  return date.toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  })
}
