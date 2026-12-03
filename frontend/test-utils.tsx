import { render, type RenderOptions } from "@testing-library/react"
import type { ReactElement, ReactNode } from "react"
import { vi } from "vitest"
import { ConversationsProvider } from "@/hooks/use-conversations"
import type { Conversation, Memory, Profile } from "@/types/api"

/**
 * Builds a real streaming `Response` from SSE frames.
 *
 * The frames are enqueued as separate byte chunks so tests exercise the same
 * buffered parsing path a network connection does — a test double that hands
 * over one finished string would prove nothing about incremental rendering.
 */
export function sseResponse(chunks: string[], init: ResponseInit = {}): Response {
  const encoder = new TextEncoder()
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk))
      controller.close()
    },
  })
  return new Response(body, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
    ...init,
  })
}

/** One SSE frame, encoded exactly as the backend encodes it. */
export function frame(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`
}

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

export function errorResponse(code: string, message: string, status: number): Response {
  return jsonResponse({ error: { code, message, details: null } }, status)
}

export function makeConversation(overrides: Partial<Conversation> = {}): Conversation {
  const now = new Date().toISOString()
  return {
    id: "conversation-1",
    title: "FastAPI learning",
    created_at: now,
    updated_at: now,
    archived: false,
    message_count: 2,
    ...overrides,
  }
}

export function makeMemory(overrides: Partial<Memory> = {}): Memory {
  const now = new Date().toISOString()
  return {
    id: "memory-1",
    category: "preference",
    content: "Prefers practical programming examples.",
    importance: 0.6,
    confidence: 0.95,
    source: "explicit_user",
    status: "active",
    created_at: now,
    updated_at: now,
    ...overrides,
  }
}

export function makeProfile(overrides: Partial<Profile> = {}): Profile {
  return { display_name: null, occupation: null, location: null, ...overrides }
}

export const emptyPage = { items: [], total: 0, limit: 20, offset: 0 }

export function page<T>(items: T[]) {
  return { items, total: items.length, limit: 20, offset: 0 }
}

/** Renders inside the conversation context that the app shell normally provides. */
export function renderWithProviders(ui: ReactElement, options?: RenderOptions) {
  function Wrapper({ children }: { children: ReactNode }) {
    return <ConversationsProvider>{children}</ConversationsProvider>
  }
  return render(ui, { wrapper: Wrapper, ...options })
}

/**
 * Routes fetch calls by URL and method, so a test declares only the endpoints
 * it cares about and unexpected calls fail loudly rather than silently.
 */
export function mockFetchRoutes(
  routes: Record<string, (url: string, init?: RequestInit) => Response | Promise<Response>>
) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    const method = (init?.method ?? "GET").toUpperCase()

    for (const [pattern, handler] of Object.entries(routes)) {
      const [routeMethod, routePath] = pattern.split(" ")
      if (routeMethod === method && url.includes(routePath)) {
        return handler(url, init)
      }
    }
    throw new Error(`Unexpected fetch: ${method} ${url}`)
  })

  vi.stubGlobal("fetch", fetchMock)
  return fetchMock
}
