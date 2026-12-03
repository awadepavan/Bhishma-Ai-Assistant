import { render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ProfileView } from "./profile-view"
import { errorResponse, jsonResponse, makeProfile, mockFetchRoutes } from "@/test-utils"

const bodyOf = (call: unknown[]) =>
  JSON.parse((call[1] as RequestInit).body as string)

describe("ProfileView", () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it("loads and displays the three profile fields", async () => {
    mockFetchRoutes({
      "GET /profile": () =>
        jsonResponse(
          makeProfile({
            display_name: "Ada",
            occupation: "Engineer",
            location: "London",
          })
        ),
    })
    render(<ProfileView />)

    expect(await screen.findByText("Ada")).toBeInTheDocument()
    expect(screen.getByText("Engineer")).toBeInTheDocument()
    expect(screen.getByText("London")).toBeInTheDocument()
  })

  it("shows unset fields plainly rather than leaving them blank", async () => {
    mockFetchRoutes({ "GET /profile": () => jsonResponse(makeProfile()) })
    render(<ProfileView />)

    expect(await screen.findAllByText("Not set")).toHaveLength(3)
  })

  it("explains how the profile differs from memory", async () => {
    mockFetchRoutes({ "GET /profile": () => jsonResponse(makeProfile()) })
    render(<ProfileView />)

    expect(
      await screen.findByText("Profile and memory are different things")
    ).toBeInTheDocument()
    expect(
      screen.getByText(/things Bhishma learns and remembers across conversations/)
    ).toBeInTheDocument()
  })

  it("opens the editor without saving anything", async () => {
    // Regression guard. When read and edit shared one form, React reused the
    // same button node and flipped its `type` to "submit" mid-click, so
    // pressing "Edit profile" immediately submitted and saved the profile.
    const fetchMock = mockFetchRoutes({
      "GET /profile": () => jsonResponse(makeProfile({ display_name: "Ada" })),
      "PATCH /profile": () => jsonResponse(makeProfile({ display_name: "Ada" })),
    })
    render(<ProfileView />)
    const user = userEvent.setup()

    await user.click(await screen.findByRole("button", { name: "Edit profile" }))

    expect(screen.getByLabelText("Display name")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Save" })).toBeInTheDocument()
    expect(
      fetchMock.mock.calls.some(([, init]) => (init as RequestInit)?.method === "PATCH")
    ).toBe(false)
  })

  it("saves edited fields through PATCH", async () => {
    const fetchMock = mockFetchRoutes({
      "GET /profile": () => jsonResponse(makeProfile({ display_name: "Ada" })),
      "PATCH /profile": () =>
        jsonResponse(makeProfile({ display_name: "Ada Lovelace", occupation: "Engineer" })),
    })
    render(<ProfileView />)
    const user = userEvent.setup()

    await user.click(await screen.findByRole("button", { name: "Edit profile" }))
    await user.clear(screen.getByLabelText("Display name"))
    await user.type(screen.getByLabelText("Display name"), "Ada Lovelace")
    await user.type(screen.getByLabelText("Occupation"), "Engineer")
    await user.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() => {
      const patch = fetchMock.mock.calls.find(
        ([, init]) => (init as RequestInit)?.method === "PATCH"
      )
      expect(bodyOf(patch!)).toEqual({
        display_name: "Ada Lovelace",
        occupation: "Engineer",
        location: null,
      })
    })

    // Back to the read-only view, showing the saved values.
    expect(await screen.findByText("Ada Lovelace")).toBeInTheDocument()
    expect(screen.queryByLabelText("Display name")).not.toBeInTheDocument()
  })

  it("clears a field by sending an explicit null", async () => {
    const fetchMock = mockFetchRoutes({
      "GET /profile": () =>
        jsonResponse(makeProfile({ display_name: "Ada", occupation: "Engineer" })),
      "PATCH /profile": () => jsonResponse(makeProfile({ occupation: "Engineer" })),
    })
    render(<ProfileView />)
    const user = userEvent.setup()

    await user.click(await screen.findByRole("button", { name: "Edit profile" }))
    await user.click(screen.getByRole("button", { name: "Clear display name" }))
    await user.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() => {
      const patch = fetchMock.mock.calls.find(
        ([, init]) => (init as RequestInit)?.method === "PATCH"
      )
      // An explicit null is how the backend distinguishes "clear this" from
      // "leave it alone"; sending "" or omitting the key would not clear it.
      expect(bodyOf(patch!).display_name).toBeNull()
    })
  })

  it("discards edits on cancel", async () => {
    mockFetchRoutes({
      "GET /profile": () => jsonResponse(makeProfile({ display_name: "Ada" })),
    })
    render(<ProfileView />)
    const user = userEvent.setup()

    await user.click(await screen.findByRole("button", { name: "Edit profile" }))
    await user.clear(screen.getByLabelText("Display name"))
    await user.type(screen.getByLabelText("Display name"), "Discarded")
    await user.click(screen.getByRole("button", { name: "Cancel" }))

    expect(screen.getByText("Ada")).toBeInTheDocument()
    expect(screen.queryByText("Discarded")).not.toBeInTheDocument()
  })

  it("shows the backend message when saving fails, keeping the edits", async () => {
    mockFetchRoutes({
      "GET /profile": () => jsonResponse(makeProfile({ display_name: "Ada" })),
      "PATCH /profile": () =>
        errorResponse("database_unavailable", "Bhishma's storage is unavailable.", 503),
    })
    render(<ProfileView />)
    const user = userEvent.setup()

    await user.click(await screen.findByRole("button", { name: "Edit profile" }))
    await user.type(screen.getByLabelText("Occupation"), "Engineer")
    await user.click(screen.getByRole("button", { name: "Save" }))

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Bhishma's storage is unavailable."
    )
    // The user's typing is not thrown away by a failed save.
    expect(screen.getByLabelText("Occupation")).toHaveValue("Engineer")
  })

  it("offers a retry when the profile cannot be loaded", async () => {
    let attempt = 0
    mockFetchRoutes({
      "GET /profile": () => {
        attempt += 1
        if (attempt === 1) throw new TypeError("Failed to fetch")
        return jsonResponse(makeProfile({ display_name: "Ada" }))
      },
    })
    render(<ProfileView />)
    const user = userEvent.setup()

    expect(await screen.findByText("Can't connect to Bhishma's server.")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Retry" }))

    expect(await screen.findByText("Ada")).toBeInTheDocument()
  })
})
