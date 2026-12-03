/** UI-side chat models. Distinct from the API's message shape. */

export type ChatMessageStatus = "complete" | "streaming" | "stopped" | "failed"

export interface ChatMessage {
  /** Local, stable for React. The server id arrives later, if at all. */
  id: string
  role: "user" | "assistant"
  content: string
  status: ChatMessageStatus
  /** Set from the `done` event once the turn is persisted. */
  serverMessageId?: string | null
  /**
   * The turn paused to catch up on a long conversation before answering.
   * Shown only while nothing has arrived yet; the first token clears it.
   */
  preparing?: boolean
  /** Coarse memory side effect for this turn: an action name and success. */
  memoryAction?: { action: string; success: boolean } | null
}
