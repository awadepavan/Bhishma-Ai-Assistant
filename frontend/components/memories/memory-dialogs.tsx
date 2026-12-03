"use client"

import { useState, type FormEvent } from "react"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { Textarea } from "@/components/ui/textarea"
import { toApiError } from "@/lib/api"
import { ALL_CATEGORIES, categoryLabel } from "@/lib/utils/memory"
import type { Memory, MemoryCategory } from "@/types/api"

interface MemoryFormDialogProps {
  open: boolean
  /** Present when editing; absent when adding. */
  memory?: Memory | null
  onClose: () => void
  onSubmit: (input: { content: string; category: MemoryCategory }) => Promise<void>
}

/**
 * Add or edit a memory.
 *
 * The text is sent exactly as typed. The frontend never rewrites or summarises
 * it — that would be a silent AI edit of the user's own words, and it would
 * cost a model request the backend deliberately avoids for memory CRUD.
 */
export function MemoryFormDialog({
  open,
  memory,
  onClose,
  onSubmit,
}: MemoryFormDialogProps) {
  return (
    <Dialog open={open} onOpenChange={(next) => !next && onClose()}>
      <DialogContent className="sm:max-w-md">
        {/* Mounted only while open, and keyed on the memory being edited, so
            the form always starts from the right values without an effect
            reaching in to reset it. */}
        {open && (
          <MemoryForm
            key={memory?.id ?? "new"}
            memory={memory ?? null}
            onClose={onClose}
            onSubmit={onSubmit}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

function MemoryForm({
  memory,
  onClose,
  onSubmit,
}: {
  memory: Memory | null
  onClose: () => void
  onSubmit: (input: { content: string; category: MemoryCategory }) => Promise<void>
}) {
  const editing = Boolean(memory)
  const [content, setContent] = useState(memory?.content ?? "")
  const [category, setCategory] = useState<MemoryCategory>(memory?.category ?? "preference")
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function handleSubmit(event: FormEvent) {
    event.preventDefault()
    const trimmed = content.trim()
    if (!trimmed) return
    setSaving(true)
    setError(null)
    try {
      await onSubmit({ content: trimmed, category })
      onClose()
    } catch (caught) {
      setError(toApiError(caught).message)
    } finally {
      setSaving(false)
    }
  }

  return (
    <form onSubmit={handleSubmit} className="grid gap-4">
      <DialogHeader>
        <DialogTitle>{editing ? "Edit memory" : "Add a memory"}</DialogTitle>
        <DialogDescription>
          {editing
            ? "You are editing this memory directly. Bhishma will use the new wording from now on."
            : "Write it in your own words. Bhishma will use it in future conversations."}
        </DialogDescription>
      </DialogHeader>

      <div className="grid gap-2">
        <Label htmlFor="memory-category">Category</Label>
        <select
          id="memory-category"
          value={category}
          onChange={(event) => setCategory(event.target.value as MemoryCategory)}
          className="h-9 rounded-lg border border-input bg-background px-2.5 text-sm focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/25 focus-visible:outline-none"
        >
          {ALL_CATEGORIES.map((value) => (
            <option key={value} value={value}>
              {categoryLabel(value)}
            </option>
          ))}
        </select>
      </div>

      <div className="grid gap-2">
        <Label htmlFor="memory-content">Memory</Label>
        <Textarea
          id="memory-content"
          value={content}
          rows={4}
          maxLength={2000}
          autoFocus
          placeholder="I prefer simple English explanations."
          onChange={(event) => setContent(event.target.value)}
        />
      </div>

      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}

      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit" disabled={saving || !content.trim()}>
          {saving ? "Saving…" : editing ? "Save changes" : "Add memory"}
        </Button>
      </DialogFooter>
    </form>
  )
}

interface DeleteMemoryDialogProps {
  memory: Memory | null
  onClose: () => void
  onDelete: (id: string) => Promise<void>
}

export function DeleteMemoryDialog({ memory, onClose, onDelete }: DeleteMemoryDialogProps) {
  return (
    <Dialog open={memory !== null} onOpenChange={(next) => !next && onClose()}>
      <DialogContent>
        {memory && (
          <DeleteMemoryBody
            key={memory.id}
            memory={memory}
            onClose={onClose}
            onDelete={onDelete}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

function DeleteMemoryBody({
  memory,
  onClose,
  onDelete,
}: {
  memory: Memory
  onClose: () => void
  onDelete: (id: string) => Promise<void>
}) {
  const [deleting, setDeleting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function handleDelete() {
    setDeleting(true)
    setError(null)
    try {
      await onDelete(memory.id)
      onClose()
    } catch (caught) {
      setError(toApiError(caught).message)
    } finally {
      setDeleting(false)
    }
  }

  return (
    <>
      <DialogHeader>
        <DialogTitle>Forget this memory?</DialogTitle>
        <DialogDescription>
          Bhishma will no longer use it in future conversations.
        </DialogDescription>
      </DialogHeader>

      <p className="rounded-lg bg-muted px-3 py-2 text-sm text-muted-foreground">
        {memory.content}
      </p>

      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}

      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          Cancel
        </Button>
        <Button type="button" variant="destructive" disabled={deleting} onClick={handleDelete}>
          {deleting ? "Forgetting…" : "Forget"}
        </Button>
      </DialogFooter>
    </>
  )
}

interface CorrectMemoryDialogProps {
  memory: Memory | null
  onClose: () => void
  onCorrect: (id: string, input: { content: string }) => Promise<void>
}

/**
 * Record that a fact changed.
 *
 * Kept visually distinct from editing, because the difference is the user's
 * and not a technical detail: editing rewrites something that was never
 * right, correcting replaces something that *was* right and no longer is. The
 * old wording is shown, and stated to be kept.
 */
export function CorrectMemoryDialog({
  memory,
  onClose,
  onCorrect,
}: CorrectMemoryDialogProps) {
  return (
    <Dialog open={memory !== null} onOpenChange={(next) => !next && onClose()}>
      <DialogContent className="sm:max-w-md">
        {memory && (
          <CorrectForm
            key={memory.id}
            memory={memory}
            onClose={onClose}
            onCorrect={onCorrect}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

function CorrectForm({
  memory,
  onClose,
  onCorrect,
}: {
  memory: Memory
  onClose: () => void
  onCorrect: (id: string, input: { content: string }) => Promise<void>
}) {
  const [content, setContent] = useState("")
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function handleSubmit(event: FormEvent) {
    event.preventDefault()
    const trimmed = content.trim()
    if (!trimmed) return
    setSaving(true)
    setError(null)
    try {
      await onCorrect(memory.id, { content: trimmed })
      onClose()
    } catch (caught) {
      setError(toApiError(caught).message)
    } finally {
      setSaving(false)
    }
  }

  return (
    <form onSubmit={handleSubmit} className="grid gap-4">
      <DialogHeader>
        <DialogTitle>Correct this information</DialogTitle>
        <DialogDescription>
          Use this when something has changed. Bhishma will use the new version
          from now on and keep the old one in your history.
        </DialogDescription>
      </DialogHeader>

      <div className="grid gap-2">
        <span className="text-sm font-medium">Currently</span>
        <p className="rounded-lg bg-muted px-3 py-2 text-sm text-muted-foreground">
          {memory.content}
        </p>
      </div>

      <div className="grid gap-2">
        <Label htmlFor="corrected-content">Correct information</Label>
        <Textarea
          id="corrected-content"
          value={content}
          rows={3}
          maxLength={2000}
          autoFocus
          placeholder="What is true now?"
          onChange={(event) => setContent(event.target.value)}
        />
      </div>

      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}

      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit" disabled={saving || !content.trim()}>
          {saving ? "Saving…" : "Save correction"}
        </Button>
      </DialogFooter>
    </form>
  )
}
