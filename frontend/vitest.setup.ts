import "@testing-library/jest-dom/vitest"
import { cleanup } from "@testing-library/react"
import { afterEach, vi } from "vitest"

// The API base URL is read at module load, so it must exist before any test
// imports the client.
process.env.NEXT_PUBLIC_BHISHMA_API_URL = "http://test.local/api/v1"

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

// jsdom implements none of these, and all are used by the chat view.
window.HTMLElement.prototype.scrollIntoView = vi.fn()
window.HTMLElement.prototype.scrollTo = vi.fn()
window.matchMedia =
  window.matchMedia ||
  ((query: string) =>
    ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }) as unknown as MediaQueryList)

/**
 * The App Router is not mounted under jsdom, so `useRouter` throws.
 *
 * Mocked globally rather than per test file: navigation is incidental to
 * almost every assertion here, and tests that do care spy on these.
 */
export const routerMock = {
  push: vi.fn(),
  replace: vi.fn(),
  back: vi.fn(),
  forward: vi.fn(),
  refresh: vi.fn(),
  prefetch: vi.fn(),
}

vi.mock("next/navigation", () => ({
  useRouter: () => routerMock,
  usePathname: () => "/chat",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
  redirect: vi.fn(),
  notFound: vi.fn(),
}))
