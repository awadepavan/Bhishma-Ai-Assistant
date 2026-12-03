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
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { toApiError } from "@/lib/api"
import type { Conversation } from "@/types/api"

interface RenameDialogProps {
  conversation: Conversation | null
  onClose: () => void
  onRename: (id: string, title: string) => Promise<void>
}

/** Renaming is a database write only — Bhishma never regenerates a title. */
export function RenameConversationDialog({
  conversation,
  onClose,
  onRename,
}: RenameDialogProps) {
  return (
    <Dialog open={conversation !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent>
        {/* Keyed and mounted only while open, so the field always starts from
            the current title rather than a stale one. */}
        {conversation && (
          <RenameForm
            key={conversation.id}
            conversation={conversation}
            onClose={onClose}
            onRename={onRename}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

function RenameForm({
  conversation,
  onClose,
  onRename,
}: {
  conversation: Conversation
  onClose: () => void
  onRename: (id: string, title: string) => Promise<void>
}) {
  const [title, setTitle] = useState(conversation.title)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function handleSubmit(event: FormEvent) {
    event.preventDefault()
    const trimmed = title.trim()
    if (!trimmed) return
    setSaving(true)
    setError(null)
    try {
      await onRename(conversation.id, trimmed)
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
        <DialogTitle>Rename conversation</DialogTitle>
        <DialogDescription>
          Only the title changes. The conversation itself is untouched.
        </DialogDescription>
      </DialogHeader>

      <div className="grid gap-2">
        <Label htmlFor="conversation-title">Title</Label>
        <Input
          id="conversation-title"
          value={title}
          autoFocus
          maxLength={200}
          onChange={(event) => setTitle(event.target.value)}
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
        <Button type="submit" disabled={saving || !title.trim()}>
          {saving ? "Saving…" : "Save"}
        </Button>
      </DialogFooter>
    </form>
  )
}

interface DeleteDialogProps {
  conversation: Conversation | null
  onClose: () => void
  onDelete: (id: string) => Promise<void>
}

export function DeleteConversationDialog({
  conversation,
  onClose,
  onDelete,
}: DeleteDialogProps) {
  return (
    <Dialog open={conversation !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent>
        {conversation && (
          <DeleteBody
            key={conversation.id}
            conversation={conversation}
            onClose={onClose}
            onDelete={onDelete}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

function DeleteBody({
  conversation,
  onClose,
  onDelete,
}: {
  conversation: Conversation
  onClose: () => void
  onDelete: (id: string) => Promise<void>
}) {
  const [deleting, setDeleting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function handleDelete() {
    setDeleting(true)
    setError(null)
    try {
      await onDelete(conversation.id)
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
        <DialogTitle>Delete this conversation?</DialogTitle>
        <DialogDescription>
          This removes its chat history. Long-term memories learned from it are not
          deleted — Bhishma will still remember what it learned.
        </DialogDescription>
      </DialogHeader>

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
          {deleting ? "Deleting…" : "Delete"}
        </Button>
      </DialogFooter>
    </>
  )
}
