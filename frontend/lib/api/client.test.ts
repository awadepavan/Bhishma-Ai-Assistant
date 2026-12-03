import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { BhishmaApiError, apiRequest, apiVoid, buildUrl, getAuthHeaders } from "./client"
import { listConversations } from "./conversations"
import { listMemories } from "./memories"
import { updateProfile } from "./profile"

/**
 * Awaits a rejection and narrows it to the one error type the client promises.
 *
 * Failing here rather than at the assertion means "it threw something else"
 * is reported as that, instead of as a confusing property mismatch.
 */
async function expectApiError(promise: Promise<unknown>): Promise<BhishmaApiError> {
  const caught = await promise.then(
    () => null,
    (error: unknown) => error
  )
  expect(caught).toBeInstanceOf(BhishmaApiError)
  return caught as BhishmaApiError
}

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

describe("api client", () => {
  let fetchMock: ReturnType<typeof vi.fn>

  beforeEach(() => {
    fetchMock = vi.fn()
    vi.stubGlobal("fetch", fetchMock)
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it("returns the parsed body of a successful response", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ status: "ok", version: "1.0.0" }))

    await expect(apiRequest("/health")).resolves.toEqual({
      status: "ok",
      version: "1.0.0",
    })
  })

  it("normalises the backend error envelope into BhishmaApiError", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse(
        {
          error: {
            code: "conversation_not_found",
            message: "That conversation no longer exists.",
            details: null,
          },
        },
        404
      )
    )

    const error = await expectApiError(apiRequest("/conversations/x"))

    expect(error.code).toBe("conversation_not_found")
    expect(error.status).toBe(404)
    expect(error.message).toBe("That conversation no longer exists.")
    expect(error.isNotFound).toBe(true)
  })

  it("keeps validation details from the envelope", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse(
        {
          error: {
            code: "validation_error",
            message: "The request was not valid.",
            details: [{ field: "message", message: "field required" }],
          },
        },
        422
      )
    )

    const error = await expectApiError(apiRequest("/chat", { method: "POST" }))

    expect(error.code).toBe("validation_error")
    expect(error.details).toEqual([{ field: "message", message: "field required" }])
  })

  it("reports a network failure as a network error rather than leaking the cause", async () => {
    fetchMock.mockRejectedValue(new TypeError("Failed to fetch"))

    const error = await expectApiError(apiRequest("/health"))

    expect(error.isNetworkError).toBe(true)
    expect(error.status).toBe(0)
    // The raw fetch message is never shown to a user.
    expect(error.message).toBe("Can't connect to Bhishma's server.")
  })

  it("does not try to parse a 204 body", async () => {
    fetchMock.mockResolvedValue(new Response(null, { status: 204 }))

    await expect(apiVoid("/conversations/x", { method: "DELETE" })).resolves.toBeUndefined()
  })

  it("survives a non-JSON error body", async () => {
    fetchMock.mockResolvedValue(
      new Response("<html>502 Bad Gateway</html>", { status: 502 })
    )

    const error = await expectApiError(apiRequest("/health"))

    expect(error.status).toBe(502)
    // The HTML body is never surfaced.
    expect(error.message).toBe("Something went wrong. Please try again.")
  })

  it("flags a quota error as one that should not be retried immediately", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse(
        { error: { code: "provider_quota_exceeded", message: "Limit reached." } },
        429
      )
    )

    const error = await expectApiError(apiRequest("/chat", { method: "POST" }))
    expect(error.isQuotaError).toBe(true)
  })

  describe("query parameters", () => {
    it("serialises provided values and omits empty ones", () => {
      const url = buildUrl("/memories", {
        limit: 50,
        offset: 0,
        query: "sapphire",
        category: undefined,
        status: null,
        blank: "",
      })

      expect(url).toContain("limit=50")
      expect(url).toContain("offset=0")
      expect(url).toContain("query=sapphire")
      // Absent filters must not become literal "undefined" strings.
      expect(url).not.toContain("category")
      expect(url).not.toContain("status")
      expect(url).not.toContain("blank")
    })

    it("encodes Unicode in a query value", () => {
      const url = buildUrl("/memories", { query: "नमस्ते 🙏" })
      const parsed = new URL(url)

      expect(parsed.searchParams.get("query")).toBe("नमस्ते 🙏")
    })

    it("passes list options through to the request", async () => {
      fetchMock.mockResolvedValue(jsonResponse({ items: [], total: 0, limit: 20, offset: 0 }))
      await listConversations({ limit: 5, offset: 10 })

      const [url] = fetchMock.mock.calls[0]
      expect(url).toContain("limit=5")
      expect(url).toContain("offset=10")
    })

    it("sends the memory search query and category", async () => {
      fetchMock.mockResolvedValue(jsonResponse({ items: [], total: 0, limit: 50, offset: 0 }))
      await listMemories({ query: "bhishma", category: "project" })

      const [url] = fetchMock.mock.calls[0]
      expect(url).toContain("query=bhishma")
      expect(url).toContain("category=project")
    })
  })

  it("sends a JSON body with the right content type", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({ display_name: "Ada", occupation: null, location: null })
    )

    await updateProfile({ display_name: "Ada", occupation: null })

    const [, init] = fetchMock.mock.calls[0]
    expect(init.method).toBe("PATCH")
    expect(init.headers["Content-Type"]).toBe("application/json")
    // An explicit null must survive serialisation: it is how a field is cleared.
    expect(JSON.parse(init.body)).toEqual({ display_name: "Ada", occupation: null })
  })

  it("round-trips Unicode through a request body", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({ display_name: "नमस्ते", occupation: null, location: null })
    )

    const profile = await updateProfile({ display_name: "नमस्ते" })
    expect(profile.display_name).toBe("नमस्ते")
  })

  it("has an authentication placeholder that currently adds nothing", () => {
    // The hook exists so a future Authorization header plugs in centrally.
    expect(getAuthHeaders()).toEqual({})
  })
})
