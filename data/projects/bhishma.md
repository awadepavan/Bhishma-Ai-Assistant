# Bhishma AI Assistant

## Project Name

Bhishma

## Project Type

Personal AI Assistant / AI Agent

## Origin

Bhishma began as a personal target set by JD Sir at Privy Stays, after Pavan
became interested in AI following the Privy Stays website work. It is his first
AI engineering project and his main portfolio piece.

Project location: `D:\Desktop files\Bhishma Ai`

## Purpose

Bhishma is Pavan's personal AI assistant. It understands his background,
preferences, projects, learning progress and previous conversations.

It is deliberately a personal assistant for one person, not a general chatbot.
A request with nothing to do with Pavan is declined rather than answered.

## Current Status — Built and Running

The following are implemented and covered by tests. This is no longer a plan.

### Stack

- Backend: Python, FastAPI, SQLAlchemy, SQLite, Alembic
- Agent framework: OpenAI Agents SDK
- Frontend: Next.js 16 with React 19 and Tailwind CSS
- Provider: Google Gemini through its OpenAI-compatible endpoint
- Chat model: `gemini-3.5-flash-lite` (an earlier Flash model had too few free
  requests per day)
- Embedding model: `gemini-embedding-001` at 768 dimensions

### Two-stage gating on every turn

```text
message
  ↓
scope guard      is this about Pavan's world at all?
  ↓ out of scope: one fixed sentence, zero provider requests
capability routing   what does this turn actually need?
  ↓
DIRECT_LLM / MEMORY / RAG / TOOLS   chosen independently, combinable
  ↓
Gemini  →  tool call if needed  →  answer
```

Both decisions are deterministic Python. No model is asked which capability to
use, because a router model would double the cost of every message.

**Important correction to earlier notes.** The capability order is *not* a
fallback chain of "Memory → RAG → Tools → LLM". Each capability is selected
independently from the evidence for it, so a turn can use none of them, one, or
several at once.

### Implemented capabilities

- Persistent conversations, stored forever, with a bounded window sent to the model
- Long-term memory across conversations, with seven memory tools
- Deterministic "remember that…" and "forget…" commands executed in Python
- Memory supersede on correction, so nothing is silently overwritten
- RAG over Pavan's own Markdown under `data/`
- Hybrid retrieval: semantic, lexical and metadata signals fused
- Conversation summarisation with separate verbatim conversation facts
- Token budgeting per context section, with unused share given back
- Four live tools: calculator, clock, weather (Open-Meteo), web search (Tavily)
- Per-turn diagnostics explaining which capability ran and why
- HTTP API under `/api/v1`, SSE streaming, a terminal client, and a web interface

### Not built

- External action tools such as booking, email or calendar. The request type is
  recognised and reported as unavailable rather than answered.
- Automatic extraction of memories from conversation. Memories are written only
  by an explicit command, a model tool call, or manual entry.

## Knowledge Base Structure

The knowledge base is Markdown under `data/`, read-only to the application. The
first folder below `data/` is the document's category.

```text
data/
├── profile/      personal, education, career
├── projects/     bhishma, privystays, other-projects
├── career/       journey, skills matrix, target role, achievements, reviews
├── learning/     python, fastapi, programming history, AI engineering, prompting, books
├── preferences/  learning style
└── personal/     fitness, finance, productivity, self-development, hardware and travel
```

Markdown is used because it is human readable, easy to edit, easy to version in
Git, easy to parse in Python, and suitable for a RAG pipeline.

Note that the earlier figure of "about 9 Markdown files" is out of date; the
knowledge base has grown well beyond that.

## Retrieval Details

- Vectors are stored in SQLite as packed float32, 768 dimensions, with the
  embedding model identity recorded per vector
- Indexing is explicit and incremental. Chat never syncs the index, because
  embedding is the only operation that spends quota in bulk
- A chunk must pass both a score threshold and a separate query-signal gate, so
  an unrelated question returns nothing rather than something plausible
- Within the lexical signal only, the sub-weights are heading 0.45, body 0.35
  and source 0.20. The three top-level signals are weighted semantic 0.55,
  lexical 0.30 and metadata 0.15 — earlier notes recorded the lexical
  sub-weights as if they were the main retrieval weights

## What Pavan Learned Building It

- Pydantic as a type spine rather than only request validation
- FastAPI, async Python, and SQLAlchemy with async SQLite
- LLM API integration and the cost model of a free-tier key
- Agent orchestration and tool calling
- Embeddings, vector similarity and hybrid ranking
- RAG chunking, retrieval, ranking and grounding
- Long-term memory design and context-window management
- Automated testing at scale, backend and frontend
- Writing a product requirements document and a capability manual for his own
  system

## Testing

Bhishma is tested offline with no external requests. Live tests against the real
provider are opt-in. Test areas include scope, routing, memory lifecycle,
semantic deduplication, knowledge loading and chunking, retrieval ranking,
conversation summarisation, context budgeting, API routes, SSE streaming and
tool failure paths.

Early manual test questions included "2 + 2", "why is the sky blue", "what
colour is an octopus", and personal project questions — chosen to check that
general questions are answered without dragging in personal context, and that
unrelated questions are declined.

## Long-Term Vision

Bhishma should keep developing into a personal AI system with reliable personal
knowledge, long-term memory, semantic retrieval, tool use, project awareness and
learning assistance — while staying cheap enough to run on a free-tier key.
