import { apiRequest, apiVoid } from "./client"
import type {
  Memory,
  MemoryCategory,
  MemoryCorrectionResponse,
  MemoryCreateResponse,
  MemoryStatus,
  Page,
} from "@/types/api"

export const MEMORY_PAGE_SIZE = 100

export interface ListMemoriesOptions {
  query?: string
  category?: MemoryCategory | null
  /** Defaults to active on the server. Pass another value to inspect history. */
  status?: MemoryStatus
  limit?: number
  offset?: number
  signal?: AbortSignal
}

/** Search is server-side keyword scoring; it costs no model request. */
export function listMemories(
  options: ListMemoriesOptions = {}
): Promise<Page<Memory>> {
  return apiRequest<Page<Memory>>("/memories", {
    query: {
      query: options.query || undefined,
      category: options.category || undefined,
      status: options.status || undefined,
      limit: options.limit ?? MEMORY_PAGE_SIZE,
      offset: options.offset ?? 0,
    },
    signal: options.signal,
  })
}

export function createMemory(input: {
  content: string
  category: MemoryCategory
}): Promise<MemoryCreateResponse> {
  return apiRequest<MemoryCreateResponse>("/memories", {
    method: "POST",
    body: input,
  })
}

/** A direct manual edit, like editing a note. No model request. */
export function updateMemory(
  id: string,
  input: { content?: string; category?: MemoryCategory }
): Promise<Memory> {
  return apiRequest<Memory>(`/memories/${id}`, { method: "PATCH", body: input })
}

/**
 * Record that a fact changed in reality.
 *
 * Distinct from `updateMemory`, and the distinction is the user's, not the
 * API's: editing fixes wording that was never right, correcting replaces
 * something that *was* right and no longer is. The old statement is kept as
 * history. Costs no model request.
 */
export function correctMemory(
  id: string,
  input: { content: string; category?: MemoryCategory }
): Promise<MemoryCorrectionResponse> {
  return apiRequest<MemoryCorrectionResponse>(`/memories/${id}/correct`, {
    method: "POST",
    body: input,
  })
}

export function deleteMemory(id: string): Promise<void> {
  return apiVoid(`/memories/${id}`, { method: "DELETE" })
}
