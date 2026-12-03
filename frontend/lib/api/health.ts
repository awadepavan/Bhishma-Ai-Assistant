import { apiRequest } from "./client"
import type { Health } from "@/types/api"

export function getHealth(signal?: AbortSignal): Promise<Health> {
  return apiRequest<Health>("/health", { signal })
}
