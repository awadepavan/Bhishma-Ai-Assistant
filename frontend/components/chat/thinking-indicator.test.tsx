import { act, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ThinkingIndicator, waitingPhrase } from "./thinking-indicator"

/**
 * What the user sees between pressing send and the first token.
 *
 * The phrase function is tested directly because it is the whole rule, and the
 * component is tested with fake timers because the behaviour under test is
 * "what appears after N seconds" — which real timers would turn into a race.
 */

describe("waitingPhrase", () => {
  it("says nothing for the first few seconds", () => {
    // Most turns answer inside this window. A label that flashes up and
    // vanishes is noise, not reassurance.
    expect(waitingPhrase(0)).toBeNull()
    expect(waitingPhrase(2)).toBeNull()
  })

  it("escalates as the wait grows", () => {
    expect(waitingPhrase(3)).toBe("Thinking")
    expect(waitingPhrase(9)).toBe("Thinking")
    expect(waitingPhrase(10)).toBe("Still thinking")
    expect(waitingPhrase(24)).toBe("Still thinking")
    expect(waitingPhrase(25)).toBe("This one is taking a while")
    expect(waitingPhrase(120)).toBe("This one is taking a while")
  })

  it("never claims work it cannot know happened", () => {
    // "Searching your notes" would be a lie on every turn that retrieves
    // nothing, and the waiting state must not invent machinery.
    const forbidden = ["search", "memory", "document", "gemini", "model", "token"]
    for (const seconds of [0, 3, 10, 25, 300]) {
      const phrase = (waitingPhrase(seconds) ?? "").toLowerCase()
      for (const word of forbidden) {
        expect(phrase).not.toContain(word)
      }
    }
  })
})

describe("ThinkingIndicator", () => {
  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it("shows the dots immediately, with no label", () => {
    const { container } = render(<ThinkingIndicator />)

    expect(container.querySelectorAll(".animate-bounce")).toHaveLength(3)
    expect(screen.queryByText("Thinking")).not.toBeInTheDocument()
  })

  it("shows a label once the wait is noticeable", async () => {
    render(<ThinkingIndicator />)

    await act(() => vi.advanceTimersByTimeAsync(4000))

    expect(screen.getByText("Thinking")).toBeInTheDocument()
  })

  it("acknowledges a long wait", async () => {
    render(<ThinkingIndicator />)

    await act(() => vi.advanceTimersByTimeAsync(26_000))

    expect(screen.getByText("This one is taking a while")).toBeInTheDocument()
  })

  it("prefers the real explanation when there is one", async () => {
    // "Catching up" is something we know happened. "Thinking" is a stand-in
    // for not knowing, so it must never replace the specific label.
    render(<ThinkingIndicator preparing />)

    await act(() => vi.advanceTimersByTimeAsync(30_000))

    expect(screen.getByText("Catching up on this conversation")).toBeInTheDocument()
    expect(screen.queryByText("This one is taking a while")).not.toBeInTheDocument()
  })

  it("hides the animation from assistive technology", () => {
    // The spoken announcement belongs to the message, which already has a
    // live region. Dots and a ticking label would only interrupt it.
    const { container } = render(<ThinkingIndicator />)

    for (const node of container.querySelectorAll("span")) {
      const spoken = node.textContent?.trim()
      if (spoken) expect(node.closest("[aria-hidden='true']")).not.toBeNull()
    }
  })
})
