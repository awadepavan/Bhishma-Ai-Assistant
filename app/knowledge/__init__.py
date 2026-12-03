"""The knowledge base: static documents you give Bhishma.

The third kind of "memory" in this project, and deliberately separate from the
other two:

* **Conversation history** — what was said, in one conversation.
* **Long-term memory** — durable facts Bhishma *learned* about you, distilled
  from conversations and stored in `memories`.
* **Knowledge base** — documents *you wrote and supplied*. Bhishma never
  authored them, never edits them, and never infers them.

That last distinction is what makes this a separate package rather than
another source feeding `app/memory/`. A memory is Bhishma's claim about you and
carries confidence, supersession and decay because it might be wrong or go
stale. A knowledge document is your own text: it is true by construction, it
changes only when you change the file, and the correct response to an edit is
to re-read the file rather than to reconcile two competing beliefs.

Nothing in this package writes to `memories`, and nothing here writes to disk
at all.
"""
