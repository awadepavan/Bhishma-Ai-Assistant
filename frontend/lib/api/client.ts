/**
 * The single place that knows how to talk to Bhishma's backend.
 *
 * Every response — success, error envelope or network failure — is normalised
 * here, so no component ever parses a `Response` or branches on a status code.
 */

import type { ApiErrorEnvelope } from "@/types/api"

/** Trailing slashes would produce `//chat` when joined with a path. */
export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_BHISHMA_API_URL ?? "http://127.0.0.1:8000/api/v1"
).replace(/\/+$/, "")

/** Codes the UI branches on. Everything else is shown as its message. */
export const ERROR_CODES = {
  conversationNotFound: "conversation_not_found",
  notFound: "not_found",
  quotaExceeded: "provider_quota_exceeded",
  rateLimited: "provider_rate_limited",
  validation: "validation_error",
  /** Client-side only: the request never reached the backend. */
  network: "network_error",
  /** Client-side only: the stream opened, then died without a terminator. */
  streamInterrupted: "stream_interrupted",
  /** Client-side only: the user pressed Stop. */
  aborted: "aborted",
} as const

export class BhishmaApiError extends Error {
  readonly code: string
  readonly status: number
  readonly details?: unknown

  constructor(message: string, code: string, status: number, details?: unknown) {
    super(message)
    this.name = "BhishmaApiError"
    this.code = code
    this.status = status
    this.details = details
  }

  /** True when the backend could not be reached at all. */
  get isNetworkError(): boolean {
    return this.code === ERROR_CODES.network
  }

  get isNotFound(): boolean {
    return (
      this.code === ERROR_CODES.conversationNotFound || this.code === ERROR_CODES.notFound
    )
  }

  /** Retrying immediately is pointless for these. */
  get isQuotaError(): boolean {
    return this.code === ERROR_CODES.quotaExceeded
  }
}

/**
 * Authentication placeholder.
 *
 * The backend has no authentication yet, so this returns nothing. When it
 * gains some, an `Authorization` header goes here and every request picks it
 * up — no call site changes.
 */
export function getAuthHeaders(): Record<string, string> {
  return {}
}

export interface RequestOptions {
  method?: string
  body?: unknown
  query?: Record<string, string | number | boolean | undefined | null>
  signal?: AbortSignal
  headers?: Record<string, string>
}

export function buildUrl(
  path: string,
  query?: RequestOptions["query"]
): string {
  const url = new URL(`${API_BASE_URL}${path}`)
  for (const [key, value] of Object.entries(query ?? {})) {
    if (value !== undefined && value !== null && value !== "") {
      url.searchParams.set(key, String(value))
    }
  }
  return url.toString()
}

/** Turn any thrown fetch failure into the one error type the UI understands. */
export function toApiError(error: unknown): BhishmaApiError {
  if (error instanceof BhishmaApiError) return error
  if (error instanceof DOMException && error.name === "AbortError") {
    return new BhishmaApiError("Request cancelled.", ERROR_CODES.aborted, 0)
  }
  return new BhishmaApiError(
    "Can't connect to Bhishma's server.",
    ERROR_CODES.network,
    0
  )
}

/** Read the error envelope, falling back safely if the body isn't one. */
async function errorFromResponse(response: Response): Promise<BhishmaApiError> {
  let code = "http_error"
  let message = "Something went wrong. Please try again."
  let details: unknown

  try {
    const body = (await response.json()) as Partial<ApiErrorEnvelope>
    if (body?.error?.message) {
      code = body.error.code || code
      message = body.error.message
      details = body.error.details
    }
  } catch {
    // A non-JSON body (a proxy error page, say) must not mask the status.
  }
  return new BhishmaApiError(message, code, response.status, details)
}

export async function apiFetch(
  path: string,
  options: RequestOptions = {}
): Promise<Response> {
  const { method = "GET", body, query, signal, headers } = options

  let response: Response
  try {
    response = await fetch(buildUrl(path, query), {
      method,
      signal,
      headers: {
        Accept: "application/json",
        ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
        ...getAuthHeaders(),
        ...headers,
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
    })
  } catch (error) {
    throw toApiError(error)
  }

  if (!response.ok) throw await errorFromResponse(response)
  return response
}

/** For endpoints that return a JSON body. */
export async function apiRequest<T>(
  path: string,
  options: RequestOptions = {}
): Promise<T> {
  const response = await apiFetch(path, options)
  // 204 has no body; parsing it would throw.
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

/** For endpoints that return 204 and nothing else. */
export async function apiVoid(
  path: string,
  options: RequestOptions = {}
): Promise<void> {
  await apiFetch(path, options)
}
