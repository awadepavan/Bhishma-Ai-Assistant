"use client"

import { useEffect, useState, type FormEvent } from "react"
import { PageHeader } from "@/components/layout/page-header"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Skeleton } from "@/components/ui/skeleton"
import { BhishmaApiError, getProfile, toApiError, updateProfile } from "@/lib/api"
import type { Profile } from "@/types/api"

const FIELDS = [
  { key: "display_name", label: "Display name", placeholder: "How Bhishma should address you" },
  { key: "occupation", label: "Occupation", placeholder: "What you do" },
  { key: "location", label: "Location", placeholder: "Where you are based" },
] as const

const EMPTY: Profile = { display_name: null, occupation: null, location: null }

/**
 * The three stable identity fields the backend defines — no more.
 *
 * Anything that changes, accumulates, or is learned belongs in memory instead,
 * which is exactly the distinction the note at the bottom explains.
 */
export function ProfileView() {
  const [profile, setProfile] = useState<Profile>(EMPTY)
  const [draft, setDraft] = useState<Profile>(EMPTY)
  const [editing, setEditing] = useState(false)
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<BhishmaApiError | null>(null)
  const [saveError, setSaveError] = useState<string | null>(null)
  const [reloadToken, setReloadToken] = useState(0)

  // Fetched inside the effect, so nothing is written synchronously on mount;
  // `reloadToken` re-runs it for Retry.
  useEffect(() => {
    const controller = new AbortController()
    let cancelled = false

    async function run() {
      try {
        const loaded = await getProfile(controller.signal)
        if (cancelled) return
        setProfile(loaded)
        setDraft(loaded)
        setError(null)
      } catch (caught) {
        const apiError = toApiError(caught)
        if (cancelled || apiError.code === "aborted") return
        setError(apiError)
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    void run()
    return () => {
      cancelled = true
      controller.abort()
    }
  }, [reloadToken])

  function retry() {
    setLoading(true)
    setError(null)
    setReloadToken((token) => token + 1)
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault()
    setSaving(true)
    setSaveError(null)
    try {
      // An empty field is sent as an explicit null, which is how the backend
      // distinguishes "clear this" from "leave it alone".
      const saved = await updateProfile({
        display_name: draft.display_name?.trim() || null,
        occupation: draft.occupation?.trim() || null,
        location: draft.location?.trim() || null,
      })
      setProfile(saved)
      setDraft(saved)
      setEditing(false)
    } catch (caught) {
      setSaveError(toApiError(caught).message)
    } finally {
      setSaving(false)
    }
  }

  return (
    <>
      <PageHeader title="Profile" />

      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto w-full max-w-2xl px-4 py-6 sm:px-6">
          {loading && <ProfileSkeleton />}

          {!loading && error && (
            <div role="alert" className="py-10 text-center">
              <p className="text-sm font-medium">
                {error.isNetworkError
                  ? "Can't connect to Bhishma's server."
                  : error.message}
              </p>
              <Button variant="outline" size="sm" className="mt-4" onClick={retry}>
                Retry
              </Button>
            </div>
          )}

          {/*
            Read and edit are two separate trees rather than one form that
            swaps its contents.

            When they shared a form, React reused the same <button> node and
            merely changed its `type` from "button" to "submit" as the state
            flipped — so the browser applied the *new* type's default action to
            the click that caused the flip, and "Edit profile" immediately
            submitted and saved. Keeping the form mounted only while editing
            removes that class of bug entirely.
          */}
          {!loading && !error && !editing && (
            <div className="grid gap-5">
              <dl className="grid gap-5">
                {FIELDS.map(({ key, label }) => (
                  <div key={key} className="grid gap-2">
                    <dt className="text-sm font-medium">{label}</dt>
                    <dd className="min-h-9 rounded-lg bg-muted/50 px-2.5 py-2 text-sm">
                      {profile[key] || <span className="text-muted-foreground">Not set</span>}
                    </dd>
                  </div>
                ))}
              </dl>

              <div>
                <Button type="button" variant="outline" onClick={() => setEditing(true)}>
                  Edit profile
                </Button>
              </div>
            </div>
          )}

          {!loading && !error && editing && (
            <form onSubmit={handleSubmit} className="grid gap-5">
              {FIELDS.map(({ key, label, placeholder }) => (
                <div key={key} className="grid gap-2">
                  <Label htmlFor={key}>{label}</Label>
                  <div className="flex gap-2">
                    <Input
                      id={key}
                      value={draft[key] ?? ""}
                      placeholder={placeholder}
                      onChange={(event) =>
                        setDraft((current) => ({ ...current, [key]: event.target.value }))
                      }
                    />
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      aria-label={`Clear ${label.toLowerCase()}`}
                      disabled={!draft[key]}
                      onClick={() => setDraft((current) => ({ ...current, [key]: null }))}
                    >
                      Clear
                    </Button>
                  </div>
                </div>
              ))}

              {saveError && (
                <p role="alert" className="text-sm text-destructive">
                  {saveError}
                </p>
              )}

              <div className="flex gap-2">
                <Button type="submit" disabled={saving}>
                  {saving ? "Saving…" : "Save"}
                </Button>
                <Button
                  type="button"
                  variant="outline"
                  onClick={() => {
                    setDraft(profile)
                    setSaveError(null)
                    setEditing(false)
                  }}
                >
                  Cancel
                </Button>
              </div>
            </form>
          )}

          <div className="mt-10 rounded-xl border border-border bg-card p-4 text-sm">
            <h2 className="font-medium">Profile and memory are different things</h2>
            <p className="mt-1.5 text-muted-foreground">
              Your profile holds basic, stable information about you. Memories are the
              things Bhishma learns and remembers across conversations — they build up
              over time, and you can review them on the Memories page.
            </p>
          </div>
        </div>
      </div>
    </>
  )
}

function ProfileSkeleton() {
  return (
    <div className="grid gap-5" aria-hidden="true">
      {[...Array(3)].map((_, index) => (
        <div key={index} className="grid gap-2">
          <Skeleton className="h-3.5 w-28" />
          <Skeleton className="h-9 w-full" />
        </div>
      ))}
    </div>
  )
}
