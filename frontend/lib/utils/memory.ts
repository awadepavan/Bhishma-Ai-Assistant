import type { MemoryCategory, MemorySource } from "@/types/api"

/**
 * Human labels for the backend's category enum.
 *
 * The API's snake_case values are an implementation detail; a user reading
 * their own memories should see "Technical skill", not `technical_skill`.
 */
export const CATEGORY_LABELS: Record<MemoryCategory, string> = {
  personal: "Personal",
  preference: "Preferences",
  education: "Education",
  career: "Career",
  project: "Projects",
  technical_skill: "Technical skills",
  learning: "Learning",
  goal: "Goals",
  decision: "Decisions",
  habit: "Habits",
  interest: "Interests",
  important_event: "Important events",
  relationship: "Relationships",
  custom: "Other",
}

/** Every category, for the add/edit dialog's picker. */
export const ALL_CATEGORIES = Object.keys(CATEGORY_LABELS) as MemoryCategory[]

/**
 * The subset offered as quick filters.
 *
 * Deliberately not every category: a filter row with fourteen chips is a
 * database view, not a product.
 */
export const FILTER_CATEGORIES: MemoryCategory[] = [
  "preference",
  "project",
  "learning",
  "career",
  "goal",
  "interest",
]

const SOURCE_LABELS: Record<MemorySource, string> = {
  explicit_user: "You asked Bhishma to remember this",
  automatic_extraction: "Learned from a conversation",
  manual_profile: "Added by you",
  system_migration: "Imported",
}

export function sourceLabel(source: MemorySource): string {
  return SOURCE_LABELS[source] ?? "Saved"
}

export function categoryLabel(category: MemoryCategory): string {
  return CATEGORY_LABELS[category] ?? "Other"
}
