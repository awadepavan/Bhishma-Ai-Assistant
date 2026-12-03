"""Conversation intelligence: summaries, conversation-local facts, context.

Three ideas are kept strictly apart in this package, because collapsing any
two of them is the failure mode it exists to prevent:

* **Conversation history** — everything actually said. Never modified, never
  summarised away; the raw rows stay in `messages` forever.
* **Conversation summary / facts** — a compressed representation of the older
  part of *one* conversation. Conversation-local, deleted with it.
* **Long-term memory** — durable facts about the user, across conversations.
  Lives in `app/memory`, and nothing here writes to it.
"""
