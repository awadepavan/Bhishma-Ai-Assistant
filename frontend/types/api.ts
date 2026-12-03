/**
 * The public Bhishma API contract, as documented by the FastAPI layer.
 *
 * These types describe what the HTTP API returns — deliberately not the
 * backend's ORM models. The frontend has no concept of tool calls, provider
 * requests, memory scoring or session storage, and must not grow one.
 */

export type MemoryCategory =
  | "personal"
  | "preference"
  | "education"
  | "career"
  | "project"
  | "technical_skill"
  | "learning"
  | "goal"
  | "decision"
  | "habit"
  | "interest"
  | "important_event"
  | "relationship"
  | "custom"

export type MemorySource =
  | "explicit_user"
  | "automatic_extraction"
  | "manual_profile"
  | "system_migration"

/**
 * Why a memory is or is not eligible for retrieval.
 *
 * The three non-active states mean genuinely different things and the UI must
 * not collapse them: "you told Bhishma to forget this", "this was replaced by
 * newer information", and "this is still true but no longer used".
 */
export type MemoryStatus = "active" | "inactive" | "superseded" | "archived"

/** Offset pagination, as returned by every list endpoint. */
export interface Page<T> {
  items: T[]
  total: number
  limit: number
  offset: number
}

export interface Conversation {
  id: string
  title: string
  created_at: string
  updated_at: string
  archived: boolean
  message_count: number
}

export interface ApiMessage {
  id: string
  role: string
  content: string
  created_at: string
}

export interface ConversationDetail extends Conversation {
  messages: ApiMessage[]
}

export interface MemoryAction {
  action: string
  success: boolean
}

export interface ChatResponse {
  conversation_id: string
  message_id: string | null
  response: string
  created_at: string
  title: string | null
  memory_action: MemoryAction | null
}

export interface Memory {
  id: string
  category: MemoryCategory
  content: string
  importance: number
  confidence: number
  source: MemorySource
  status: MemoryStatus
  created_at: string
  updated_at: string
  /** Wording of the memory that replaced this one. History views only. */
  replaced_by?: string | null
  /** Wording of the memory this one replaced. History views only. */
  replaces?: string | null
}

export interface MemoryCorrectionResponse {
  memory: Memory
  superseded: Memory | null
}

export interface MemoryCreateResponse {
  memory: Memory | null
  /** add, duplicate, update or ignore — the backend deduplicates on write. */
  action: string
}

export interface Profile {
  display_name: string | null
  occupation: string | null
  location: string | null
}

export interface Health {
  status: string
  version: string
}

/** The single error envelope every endpoint uses on failure. */
export interface ApiErrorEnvelope {
  error: {
    code: string
    message: string
    details?: unknown
  }
}

/**
 * One choice a conversation made, with how settled it is.
 *
 * The state matters as much as the subject: "considered" and "decided" are
 * different facts, and a UI that shows only the subject invents a commitment.
 */
export interface ConversationDecision {
  subject: string
  state: "considered" | "proposed" | "decided" | "rejected"
}

/** The derived summary of one conversation. Read-only by design. */
export interface ConversationSummary {
  overview: string
  current_goal: string | null
  decisions: ConversationDecision[]
  constraints: string[]
  important_facts: string[]
  unresolved_items: string[]
  covered_through_message: number
  revision: number
}

/**
 * What Bhishma carries forward in a long conversation.
 *
 * Deliberately narrow: a summary, some conversation-local details, and two
 * counts. Nothing here describes prompts, models, budgets or scoring.
 */
export interface ConversationContext {
  conversation_id: string
  summary: ConversationSummary | null
  facts: string[]
  message_count: number
  summarised_message_count: number
}
