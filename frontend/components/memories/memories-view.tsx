"use client"

import { useCallback, useEffect, useMemo, useState } from "react"
import { History, MoreHorizontal, Pencil, Plus, Search, Trash2 } from "lucide-react"
import { PageHeader } from "@/components/layout/page-header"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Skeleton } from "@/components/ui/skeleton"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import {
  CorrectMemoryDialog,
  DeleteMemoryDialog,
  MemoryFormDialog,
} from "./memory-dialogs"
import {
  BhishmaApiError,
  correctMemory,
  createMemory,
  deleteMemory,
  listMemories,
  toApiError,
  updateMemory,
} from "@/lib/api"
import { useDebouncedValue } from "@/hooks/use-debounced-value"
import {
  CATEGORY_LABELS,
  FILTER_CATEGORIES,
  categoryLabel,
  sourceLabel,
} from "@/lib/utils/memory"
import { formatDate } from "@/lib/utils/dates"
import { cn } from "@/lib/utils"
import type { Memory, MemoryCategory, MemoryStatus } from "@/types/api"

/**
 * The three views a user actually needs.
 *
 * Named in plain words rather than by database status: "Superseded" and
 * "inactive" are internal vocabulary, and nobody managing their own memories
 * should have to learn it.
 */
const STATUS_TABS: { value: MemoryStatus; label: string; hint: string }[] = [
  {
    value: "active",
    label: "Active",
    hint: "Things Bhishma uses in conversations.",
  },
  {
    value: "superseded",
    label: "Replaced",
    hint: "Older versions of facts that have since changed.",
  },
  {
    value: "archived",
    label: "Archived",
    hint: "Kept for reference, but no longer used in answers.",
  },
]

/**
 * Long-term memory, presented as things Bhishma knows rather than as rows in a
 * table. Every action here is a plain database write on the backend: nothing on
 * this page costs a model request.
 */
export function MemoriesView() {
  const [memories, setMemories] = useState<Memory[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<BhishmaApiError | null>(null)

  const [search, setSearch] = useState("")
  const [category, setCategory] = useState<MemoryCategory | null>(null)
  const debouncedSearch = useDebouncedValue(search, 300)

  const [adding, setAdding] = useState(false)
  const [editing, setEditing] = useState<Memory | null>(null)
  const [deleting, setDeleting] = useState<Memory | null>(null)
  const [correcting, setCorrecting] = useState<Memory | null>(null)
  const [status, setStatus] = useState<MemoryStatus>("active")
  const [reloadToken, setReloadToken] = useState(0)

  // The fetch lives inside the effect so nothing is written synchronously on
  // mount; `reloadToken` re-runs it after a create or edit, and for Retry.
  useEffect(() => {
    const controller = new AbortController()
    let cancelled = false

    async function run() {
      try {
        const page = await listMemories({
          query: debouncedSearch.trim() || undefined,
          category,
          status,
          signal: controller.signal,
        })
        if (cancelled) return
        setMemories(page.items)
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
  }, [debouncedSearch, category, status, reloadToken])

  const reload = useCallback(() => setReloadToken((token) => token + 1), [])

  /** Retry is a user action, so the loading state can be shown immediately. */
  function retry() {
    setLoading(true)
    setError(null)
    reload()
  }

  // Grouping by category is what turns a list of rows into something readable.
  const groups = useMemo(() => {
    const buckets = new Map<MemoryCategory, Memory[]>()
    for (const memory of memories) {
      const existing = buckets.get(memory.category)
      if (existing) existing.push(memory)
      else buckets.set(memory.category, [memory])
    }
    return (Object.keys(CATEGORY_LABELS) as MemoryCategory[])
      .filter((key) => buckets.has(key))
      .map((key) => ({ category: key, items: buckets.get(key)! }))
  }, [memories])

  const filtering = Boolean(debouncedSearch.trim()) || category !== null

  return (
    <>
      <PageHeader title="Memories" />

      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto w-full max-w-3xl px-4 py-6 sm:px-6">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
            <div className="relative flex-1">
              <Search
                className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground"
                aria-hidden="true"
              />
              <Input
                type="search"
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                placeholder="Search memories…"
                aria-label="Search memories"
                className="pl-9"
              />
            </div>
            <Button className="gap-1.5" onClick={() => setAdding(true)}>
              <Plus aria-hidden="true" />
              Add memory
            </Button>
          </div>

          <div
            role="tablist"
            aria-label="Memory status"
            className="mt-4 flex gap-1 border-b border-border"
          >
            {STATUS_TABS.map((tab) => (
              <button
                key={tab.value}
                type="button"
                role="tab"
                aria-selected={status === tab.value}
                title={tab.hint}
                onClick={() => setStatus(tab.value)}
                className={cn(
                  "-mb-px border-b-2 px-3 py-2 text-sm font-medium transition-colors",
                  "focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none",
                  status === tab.value
                    ? "border-primary text-foreground"
                    : "border-transparent text-muted-foreground hover:text-foreground"
                )}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <p className="mt-2 text-xs text-muted-foreground">
            {STATUS_TABS.find((tab) => tab.value === status)?.hint}
          </p>

          <div
            className="mt-3 flex flex-wrap gap-1.5"
            role="group"
            aria-label="Filter by category"
          >
            <FilterChip active={category === null} onClick={() => setCategory(null)}>
              All
            </FilterChip>
            {FILTER_CATEGORIES.map((value) => (
              <FilterChip
                key={value}
                active={category === value}
                onClick={() => setCategory(category === value ? null : value)}
              >
                {categoryLabel(value)}
              </FilterChip>
            ))}
          </div>

          <div className="mt-6">
            {loading && <MemorySkeleton />}

            {!loading && error && <ErrorBlock error={error} onRetry={retry} />}

            {!loading && !error && memories.length === 0 && (
              <EmptyMemories filtering={filtering} status={status} />
            )}

            {!loading &&
              !error &&
              groups.map((group) => (
                <section key={group.category} className="mb-7">
                  <h2 className="border-b border-border pb-1.5 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
                    {categoryLabel(group.category)}
                  </h2>
                  <ul className="mt-1">
                    {group.items.map((memory) => (
                      <li
                        key={memory.id}
                        className="group/memory flex items-start gap-2 border-b border-border/60 py-3 last:border-b-0"
                      >
                        <div className="min-w-0 flex-1">
                          <p className="text-sm leading-relaxed">{memory.content}</p>
                          {memory.replaced_by && (
                            <p className="mt-1.5 flex items-start gap-1.5 text-xs text-muted-foreground">
                              <History
                                className="mt-0.5 size-3 shrink-0"
                                aria-hidden="true"
                              />
                              <span>
                                Replaced by{" "}
                                <span className="text-foreground">
                                  {memory.replaced_by}
                                </span>
                              </span>
                            </p>
                          )}
                          <p className="mt-1 text-xs text-muted-foreground">
                            {sourceLabel(memory.source)} · {formatDate(memory.created_at)}
                          </p>
                        </div>
                        <DropdownMenu>
                          <DropdownMenuTrigger
                            render={
                              <Button
                                variant="ghost"
                                size="icon-xs"
                                aria-label="Memory actions"
                                className="shrink-0 opacity-100 transition-opacity sm:opacity-0 sm:group-hover/memory:opacity-100 sm:focus-visible:opacity-100 sm:aria-expanded:opacity-100"
                              />
                            }
                          >
                            <MoreHorizontal aria-hidden="true" />
                          </DropdownMenuTrigger>
                          <DropdownMenuContent align="end" className="w-52">
                            {/* Three verbs, three different meanings. The
                                labels spell out which is which, because "edit"
                                and "correct" are easy to confuse and only one
                                of them keeps the previous version. */}
                            <DropdownMenuItem onClick={() => setEditing(memory)}>
                              <Pencil aria-hidden="true" />
                              Edit wording
                            </DropdownMenuItem>
                            {status === "active" && (
                              <DropdownMenuItem onClick={() => setCorrecting(memory)}>
                                <History aria-hidden="true" />
                                Correct information
                              </DropdownMenuItem>
                            )}
                            <DropdownMenuItem
                              variant="destructive"
                              onClick={() => setDeleting(memory)}
                            >
                              <Trash2 aria-hidden="true" />
                              Forget
                            </DropdownMenuItem>
                          </DropdownMenuContent>
                        </DropdownMenu>
                      </li>
                    ))}
                  </ul>
                </section>
              ))}
          </div>
        </div>
      </div>

      <MemoryFormDialog
        open={adding}
        onClose={() => setAdding(false)}
        onSubmit={async (input) => {
          await createMemory(input)
          reload()
        }}
      />
      <MemoryFormDialog
        open={editing !== null}
        memory={editing}
        onClose={() => setEditing(null)}
        onSubmit={async (input) => {
          if (!editing) return
          await updateMemory(editing.id, input)
          reload()
        }}
      />
      <CorrectMemoryDialog
        memory={correcting}
        onClose={() => setCorrecting(null)}
        onCorrect={async (id, input) => {
          await correctMemory(id, input)
          // Both the active and the replaced lists changed. Reloading the
          // current view is enough, and costs no model request.
          reload()
        }}
      />
      <DeleteMemoryDialog
        memory={deleting}
        onClose={() => setDeleting(null)}
        onDelete={async (id) => {
          await deleteMemory(id)
          setMemories((current) => current.filter((item) => item.id !== id))
        }}
      />
    </>
  )
}

function FilterChip({
  active,
  onClick,
  children,
}: {
  active: boolean
  onClick: () => void
  children: React.ReactNode
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onClick}
      className={cn(
        "rounded-full border px-3 py-1 text-xs font-medium transition-colors",
        "focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none",
        active
          ? "border-transparent bg-accent text-accent-foreground"
          : "border-border text-muted-foreground hover:text-foreground"
      )}
    >
      {children}
    </button>
  )
}

function EmptyMemories({
  filtering,
  status,
}: {
  filtering: boolean
  status: MemoryStatus
}) {
  if (filtering) {
    return (
      <p className="py-10 text-center text-sm text-muted-foreground">
        No memories match that search.
      </p>
    )
  }
  if (status === "superseded") {
    return (
      <p className="py-12 text-center text-sm text-muted-foreground">
        Nothing has been replaced yet. When you correct something Bhishma knows,
        the previous version is kept here.
      </p>
    )
  }
  if (status === "archived") {
    return (
      <p className="py-12 text-center text-sm text-muted-foreground">
        Nothing is archived. Memories that stop being relevant can be kept here
        instead of being forgotten.
      </p>
    )
  }
  return (
    <div className="py-12 text-center">
      <p className="text-sm font-medium">
        Bhishma doesn&apos;t have any saved memories yet.
      </p>
      <p className="mx-auto mt-2 max-w-sm text-sm text-muted-foreground">
        You can tell Bhishma{" "}
        <span className="text-foreground">
          &ldquo;Remember that I prefer practical examples.&rdquo;
        </span>{" "}
        in any conversation, and it will be saved here.
      </p>
    </div>
  )
}

function ErrorBlock({ error, onRetry }: { error: BhishmaApiError; onRetry: () => void }) {
  return (
    <div role="alert" className="py-10 text-center">
      <p className="text-sm font-medium">
        {error.isNetworkError ? "Can't connect to Bhishma's server." : error.message}
      </p>
      <Button variant="outline" size="sm" className="mt-4" onClick={onRetry}>
        Retry
      </Button>
    </div>
  )
}

function MemorySkeleton() {
  return (
    <div className="space-y-4" aria-hidden="true">
      {[...Array(5)].map((_, index) => (
        <div key={index} className="space-y-2">
          <Skeleton className="h-3.5 w-24" />
          <Skeleton className="h-4 w-full" />
          <Skeleton className="h-3 w-32" />
        </div>
      ))}
    </div>
  )
}
