import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import { MemoriesView } from "./memories-view"
import { jsonResponse, makeMemory, mockFetchRoutes, page } from "@/test-utils"

const ACTIVE = [
  makeMemory({
    id: "m-career",
    category: "career",
    content: "Works as a Web Developer.",
  }),
  makeMemory({
    id: "m-pref",
    category: "preference",
    content: "Prefers practical programming examples.",
  }),
]

const SUPERSEDED = [
  makeMemory({
    id: "m-old",
    category: "career",
    content: "Works as a Junior Developer.",
    status: "superseded",
    replaced_by: "Works as a Web Developer.",
  }),
]

const ARCHIVED = [
  makeMemory({
    id: "m-archived",
    category: "learning",
    content: "Was learning Perl.",
    status: "archived",
  }),
]

/** Serves each status view from the same mocked endpoint. */
function mockByStatus(overrides: Record<string, () => Response> = {}) {
  return mockFetchRoutes({
    "GET /memories": (url) => {
      if (url.includes("status=superseded")) return jsonResponse(page(SUPERSEDED))
      if (url.includes("status=archived")) return jsonResponse(page(ARCHIVED))
      return jsonResponse(page(ACTIVE))
    },
    ...overrides,
  })
}

describe("memory status views", () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it("offers the three views in plain words", async () => {
    mockByStatus()
    render(<MemoriesView />)

    await screen.findByText("Works as a Web Developer.")
    // Not "superseded" and "inactive": nobody managing their own memories
    // should have to learn the database's vocabulary.
    expect(screen.getByRole("tab", { name: "Active" })).toBeInTheDocument()
    expect(screen.getByRole("tab", { name: "Replaced" })).toBeInTheDocument()
    expect(screen.getByRole("tab", { name: "Archived" })).toBeInTheDocument()
  })

  it("starts on the active view", async () => {
    mockByStatus()
    render(<MemoriesView />)

    await screen.findByText("Works as a Web Developer.")
    expect(screen.getByRole("tab", { name: "Active" })).toHaveAttribute(
      "aria-selected",
      "true"
    )
  })

  it("asks the API for the selected status", async () => {
    const fetchMock = mockByStatus()
    render(<MemoriesView />)
    const user = userEvent.setup()

    await screen.findByText("Works as a Web Developer.")
    await user.click(screen.getByRole("tab", { name: "Replaced" }))

    await waitFor(() =>
      expect(String(fetchMock.mock.calls.at(-1)![0])).toContain("status=superseded")
    )
  })

  it("shows what replaced a superseded memory", async () => {
    mockByStatus()
    render(<MemoriesView />)
    const user = userEvent.setup()

    await screen.findByText("Works as a Web Developer.")
    await user.click(screen.getByRole("tab", { name: "Replaced" }))

    expect(await screen.findByText("Works as a Junior Developer.")).toBeInTheDocument()
    expect(screen.getByText(/Replaced by/)).toBeInTheDocument()
  })

  it("never shows an identifier", async () => {
    mockByStatus()
    const { container } = render(<MemoriesView />)
    const user = userEvent.setup()

    await screen.findByText("Works as a Web Developer.")
    await user.click(screen.getByRole("tab", { name: "Replaced" }))
    await screen.findByText("Works as a Junior Developer.")

    // The relationship is described in wording, not in ids.
    expect(container.textContent).not.toContain("m-old")
    expect(container.textContent).not.toContain("m-career")
  })

  it("explains an empty replaced view", async () => {
    mockFetchRoutes({
      // The active view now sends status=active explicitly, so match the
      // specific history statuses rather than the presence of the parameter.
      "GET /memories": (url) =>
        url.includes("status=superseded") || url.includes("status=archived")
          ? jsonResponse(page([]))
          : jsonResponse(page(ACTIVE)),
    })
    render(<MemoriesView />)
    const user = userEvent.setup()

    await screen.findByText("Works as a Web Developer.")
    await user.click(screen.getByRole("tab", { name: "Replaced" }))

    expect(await screen.findByText(/Nothing has been replaced yet/)).toBeInTheDocument()
  })

  it("explains an empty archived view", async () => {
    mockFetchRoutes({
      // The active view now sends status=active explicitly, so match the
      // specific history statuses rather than the presence of the parameter.
      "GET /memories": (url) =>
        url.includes("status=superseded") || url.includes("status=archived")
          ? jsonResponse(page([]))
          : jsonResponse(page(ACTIVE)),
    })
    render(<MemoriesView />)
    const user = userEvent.setup()

    await screen.findByText("Works as a Web Developer.")
    await user.click(screen.getByRole("tab", { name: "Archived" }))

    expect(await screen.findByText(/Nothing is archived/)).toBeInTheDocument()
  })
})

describe("correcting a memory", () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  async function openCorrectDialog() {
    const user = userEvent.setup()
    const row = (await screen.findByText("Works as a Web Developer.")).closest("li")!
    await user.click(within(row).getByRole("button", { name: "Memory actions" }))
    await user.click(await screen.findByRole("menuitem", { name: "Correct information" }))
    return { user, dialog: await screen.findByRole("dialog") }
  }

  it("offers editing and correcting as distinct actions", async () => {
    mockByStatus()
    render(<MemoriesView />)
    const user = userEvent.setup()

    const row = (await screen.findByText("Works as a Web Developer.")).closest("li")!
    await user.click(within(row).getByRole("button", { name: "Memory actions" }))

    // Two different verbs, because only one of them keeps history.
    expect(await screen.findByRole("menuitem", { name: "Edit wording" })).toBeInTheDocument()
    expect(screen.getByRole("menuitem", { name: "Correct information" })).toBeInTheDocument()
    expect(screen.getByRole("menuitem", { name: "Forget" })).toBeInTheDocument()
  })

  it("shows the current wording and explains what will happen", async () => {
    mockByStatus()
    render(<MemoriesView />)
    const { dialog } = await openCorrectDialog()

    expect(within(dialog).getByText("Works as a Web Developer.")).toBeInTheDocument()
    expect(within(dialog).getByText(/keep the old one in your history/)).toBeInTheDocument()
  })

  it("posts to the correction endpoint, not PATCH", async () => {
    const fetchMock = mockByStatus({
      "POST /memories/m-career/correct": () =>
        jsonResponse({
          memory: makeMemory({ id: "m-new", content: "Works as an AI Engineer." }),
          superseded: makeMemory({
            id: "m-career",
            content: "Works as a Web Developer.",
            status: "superseded",
          }),
        }),
    })
    render(<MemoriesView />)
    const { user, dialog } = await openCorrectDialog()

    await user.type(
      within(dialog).getByLabelText("Correct information"),
      "Works as an AI Engineer."
    )
    await user.click(within(dialog).getByRole("button", { name: "Save correction" }))

    await waitFor(() => {
      const call = fetchMock.mock.calls.find(([url]) =>
        String(url).includes("/correct")
      )
      expect(call).toBeDefined()
      const init = call![1] as RequestInit
      expect(init.method).toBe("POST")
      expect(JSON.parse(init.body as string)).toEqual({
        content: "Works as an AI Engineer.",
      })
    })

    // No PATCH: a correction is not an in-place edit.
    expect(
      fetchMock.mock.calls.some(([, init]) => (init as RequestInit)?.method === "PATCH")
    ).toBe(false)
  })

  it("refreshes the list after a correction", async () => {
    let corrected = false
    mockFetchRoutes({
      "GET /memories": (url) => {
        if (url.includes("status=superseded")) return jsonResponse(page(SUPERSEDED))
        return jsonResponse(
          page(
            corrected
              ? [makeMemory({ id: "m-new", content: "Works as an AI Engineer." })]
              : ACTIVE
          )
        )
      },
      "POST /memories/m-career/correct": () => {
        corrected = true
        return jsonResponse({
          memory: makeMemory({ id: "m-new", content: "Works as an AI Engineer." }),
          superseded: null,
        })
      },
    })
    render(<MemoriesView />)
    const { user, dialog } = await openCorrectDialog()

    await user.type(
      within(dialog).getByLabelText("Correct information"),
      "Works as an AI Engineer."
    )
    await user.click(within(dialog).getByRole("button", { name: "Save correction" }))

    expect(await screen.findByText("Works as an AI Engineer.")).toBeInTheDocument()
    await waitFor(() =>
      expect(screen.queryByText("Works as a Web Developer.")).not.toBeInTheDocument()
    )
  })

  it("keeps the dialog open and reports a failure", async () => {
    mockByStatus({
      "POST /memories/m-career/correct": () =>
        jsonResponse(
          {
            error: {
              code: "database_unavailable",
              message: "Bhishma's storage is unavailable.",
              details: null,
            },
          },
          503
        ),
    })
    render(<MemoriesView />)
    const { user, dialog } = await openCorrectDialog()

    await user.type(within(dialog).getByLabelText("Correct information"), "Something else.")
    await user.click(within(dialog).getByRole("button", { name: "Save correction" }))

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Bhishma's storage is unavailable."
    )
    expect(screen.getByRole("dialog")).toBeInTheDocument()
  })

  it("does not offer correction on a replaced memory", async () => {
    mockByStatus()
    render(<MemoriesView />)
    const user = userEvent.setup()

    await screen.findByText("Works as a Web Developer.")
    await user.click(screen.getByRole("tab", { name: "Replaced" }))

    const row = (await screen.findByText("Works as a Junior Developer.")).closest("li")!
    await user.click(within(row).getByRole("button", { name: "Memory actions" }))

    // Correcting history makes no sense: it has already been replaced.
    expect(await screen.findByRole("menuitem", { name: "Edit wording" })).toBeInTheDocument()
    expect(
      screen.queryByRole("menuitem", { name: "Correct information" })
    ).not.toBeInTheDocument()
  })
})

describe("memory search", () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it("sends the query to the backend, which decides how to match it", async () => {
    // Semantic matching is the server's job. The client sends words and
    // renders what comes back; it has no notion of embeddings at all.
    const fetchMock = mockFetchRoutes({
      "GET /memories": (url) =>
        url.includes("query=")
          ? jsonResponse(page([ACTIVE[1]]))
          : jsonResponse(page(ACTIVE)),
    })
    render(<MemoriesView />)
    const user = userEvent.setup()

    await screen.findByText("Works as a Web Developer.")
    await user.type(screen.getByLabelText("Search memories"), "hands-on learning")

    expect(
      await screen.findByText("Prefers practical programming examples.")
    ).toBeInTheDocument()
    await waitFor(() =>
      expect(String(fetchMock.mock.calls.at(-1)![0])).toContain("query=hands-on+learning")
    )
  })

  it("never mentions embeddings or vectors", async () => {
    mockByStatus()
    const { container } = render(<MemoriesView />)
    await screen.findByText("Works as a Web Developer.")

    const text = (container.textContent ?? "").toLowerCase()
    for (const word of ["embedding", "vector", "cosine", "similarity"]) {
      expect(text).not.toContain(word)
    }
  })
})
