import { apiRequest } from "./client"
import type { Profile } from "@/types/api"

export function getProfile(signal?: AbortSignal): Promise<Profile> {
  return apiRequest<Profile>("/profile", { signal })
}

/**
 * Partial update. An explicit `null` clears a field; an omitted key leaves it
 * alone — which is exactly how the backend distinguishes the two.
 */
export function updateProfile(input: Partial<Profile>): Promise<Profile> {
  return apiRequest<Profile>("/profile", { method: "PATCH", body: input })
}
