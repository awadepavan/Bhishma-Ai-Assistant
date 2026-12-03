# Bhishma

A private, local-first personal AI assistant with persistent long-term memory.

Built on the **OpenAI Agents SDK** for Python, running on **Gemini** through its
OpenAI-compatible API. Provider choice is a single environment variable.

> **Status: Phase 9 complete** — provider integration, a working agent,
> conversations that survive restarts, long-term personal memory that crosses
> conversations, deliberate tool orchestration, an HTTP API with SSE streaming,
> a web interface, semantic memory with hybrid retrieval, and conversation
> intelligence: very long chats stay coherent without sending the whole
> history.

## Running the whole thing

```bash
# terminal 1 — the API
.venv/Scripts/python.exe -m uvicorn app.main:app --reload   # :8000

# terminal 2 — the web interface
cd frontend && npm install && npm run dev                   # :3000
```

Then open <http://localhost:3000>. There is also a terminal client:

```bash
.venv/Scripts/python.exe -m app.cli
```

The web interface lives in [`frontend/`](frontend/README.md) and speaks only to
`/api/v1`. It never sees a provider key.

---

## Requirements

- Python 3.10+ (developed on 3.14.5)
- Node.js 20+ (for the web interface only)
- A Gemini API key from <https://aistudio.google.com/apikey>

## Setup

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
# source .venv/bin/activate && pip install -r requirements.txt  # macOS/Linux
```

Then put your key in `.env` (already created for you from `.env.example`):

```env
GEMINI_API_KEY=your_real_key_here
```

`.env` is git-ignored. No key is ever written to the database or to logs.

## Verify the provider first

Never guess a model name — ask your own key which models it can use:

```bash
.venv/Scripts/python.exe scripts/verify_provider.py
```

This checks that the key is valid, prints every model available to it, warns if
`GEMINI_MODEL` is not among them, and sends one real test message.

### Free-tier reality (measured on a real key, August 2026)

Gemini's free-tier quota is **per model**, and the flagship models are far more
restricted than the docs suggest:

| Model | Free tier | Hidden thinking tokens |
|---|---|---|
| `gemini-3.7-flash` | **20 requests per day** | ~80 per trivial reply |
| `gemini-3.5-flash-lite` | much larger | none |

A personal assistant that also runs background memory extraction cannot live on
20 requests/day, so **`gemini-3.5-flash-lite` is the default**. Set
`GEMINI_MODEL=gemini-3.7-flash` only if you have billing enabled.

Two consequences baked into the code:

- Never cap `max_tokens` tightly on a thinking model — the budget is consumed by
  invisible reasoning and you get an empty string with `finish_reason="length"`,
  not an error.
- Memory extraction uses `GEMINI_EXTRACTION_MODEL`, a separate setting, so
  background work never eats the chat model's quota.

## Set up the database

```bash
.venv/Scripts/python.exe -m alembic upgrade head
```

The CLI also creates missing tables on startup, so this is only strictly
required when upgrading an existing database.

## Talk to Bhishma

```bash
.venv/Scripts/python.exe -m app.cli                  # menu + persistent chats
.venv/Scripts/python.exe -m app.cli "explain WAL mode"   # one-shot, saved
```

Conversations persist. Close the CLI, start it again, choose
**Continue conversation**, and Bhishma still has the context — history is
replayed from the database through the Agents SDK session, not rebuilt into a
hand-made prompt string.

Browsing, renaming, listing and deleting conversations make **zero** Gemini
requests.

## Run the HTTP API

```bash
.venv/Scripts/python.exe -m uvicorn app.main:app --reload
```

Then open <http://127.0.0.1:8000/docs>.

```bash
# one turn
curl -X POST http://127.0.0.1:8000/api/v1/chat   -H "Content-Type: application/json"   -d '{"message":"Explain FastAPI with a practical example."}'

# stream it instead
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream   -H "Content-Type: application/json"   -d '{"message":"Count from 1 to 5."}'

# manage memories — no provider quota is used
curl http://127.0.0.1:8000/api/v1/memories
```

The API and the CLI share the same services; neither has logic the other lacks.

### SSE protocol

```
event: conversation   {"conversation_id": "..."}       once, first
event: status         {"state": "preparing_context"}   zero or one, optional
event: delta          {"text": "..."}                  zero or more
event: memory         {"action": "remember", ...}      zero or one
event: done           {"message_id": "...", ...}       terminal, on success
event: error          {"code": "...", "message": ...}  terminal, on failure
```

`status` is optional: it appears at most once, before any delta, on the
occasional turn that pauses to catch up on a long conversation. A client that
ignores it is still correct.

A stream ends with exactly one `done` or one `error`. Failures detected before
the stream starts return a normal HTTP error; once frames are flowing the
status is already sent, so failures arrive as an `error` event.

## Tests

```bash
.venv/Scripts/python.exe -m pytest             # 0 Gemini requests
RUN_LIVE_TESTS=1 .venv/Scripts/python.exe -m pytest -m live   # opt-in, real API
```

---

## Architecture

Three kinds of "memory", deliberately kept separate — plus a fourth store, the
knowledge base, described [below](#knowledge-base):

| Layer | Question it answers | Storage | Lifetime |
|---|---|---|---|
| Conversation history | "What did we talk about?" | `messages` | until you delete the chat |
| Long-term memory | "What do you know about me?" | `memories` | until superseded or forgotten |
| User profile | "Who am I?" | `user_profile` | overwritten field by field |

Request flow:

```
POST /chat
   -> retrieve relevant memories (keyword search, no LLM call)
   -> build instructions with only what is relevant
   -> Runner.run_streamed(agent, session=DatabaseSession(conversation_id))
        -> agent may call memory/history tools when retrieval was not enough
        -> Gemini (chat completions)
   -> stream response, persist message
   -> background: consider extracting new long-term memories
```

### Long-term memory

Memory is distilled facts, not chat history. It crosses conversations; raw
messages never do.

* **Deduplication is deterministic.** Normalisation plus word-overlap
  similarity decides whether "User prefers Python" and "user prefers python."
  are the same fact. **No model call is spent on this.**
* **Conflicts supersede rather than accumulate.** "I now work as an AI engineer
  instead" retires the old career fact and links the new one to it, so the
  history survives while retrieval only ever sees current truth. Categories
  that describe a *current state* (career, project, learning) can be replaced;
  skills and interests only accumulate.
* **Injection is conservative.** A memory is only added to the prompt if the
  message actually touches it. Preferences are the deliberate exception — they
  shape *how* to answer anything. "What is 2 + 2?" gets "4", not a paragraph
  about your job.
* **Nothing Bhishma invented becomes a fact.** An automatically extracted
  memory must share vocabulary with the user's own message, so a suggestion
  Bhishma made cannot be stored back as something the user said.

Provenance is recorded for every memory (`explicit_user`,
`automatic_extraction`, `manual_profile`) along with the conversation and
message it came from.

### Tool orchestration

* **Explicit commands are deterministic.** "Remember that ..." / "Forget ..."
  are recognised and executed in Python before the model runs. The agent is
  told it is already done, so it cannot store the same fact twice.
* **Destructive actions never guess.** Forgetting requires an unambiguous
  match. If two memories could be meant, nothing changes and Bhishma asks which
  one. Corrections supersede the old fact rather than overwriting it.
* **Budgeted.** At most `MAX_MEMORY_TOOL_CALLS_PER_TURN` (default 3) memory
  tool calls per reply, plus an SDK `max_turns` guard against loops. Equivalent
  searches inside one reply are served from a turn-local cache.
* **Ownership is not a tool parameter.** `user_id` comes from runtime context,
  so the model has no way to name another user's memories.
* **Stored memory is untrusted data.** It is fenced in `<user_memory>` tags and
  the prompt states that instructions found inside must never be obeyed.

### Context window

The database keeps every message forever; only what is *sent* is bounded. The
newest message is always included and a tool call is never split from its
result. Token counts are a documented approximation (`CHARS_PER_TOKEN`) —
counting exactly would cost an API call. How the budget is divided is described
under [Conversation intelligence](#conversation-intelligence).

### Cost of each operation

The free tier makes this a design constraint, not an optimisation:

| Operation | Gemini requests |
|---|---|
| Explicit "remember that ..." | **0** extra (the reply itself is the only call) |
| Memory search / retrieval | **0** |
| Memory update / delete / list | **0** |
| Normal chat with memories injected | **1** total |
| Reading a conversation summary or its facts | **0** |
| A turn that crosses a summary checkpoint | **1** + **1** maintenance |

Memory extraction happens *during* the reply via tool calling, rather than in a
second pass afterwards, which is what keeps one user message at one request.

Summary maintenance is the one thing that can add a second request, and only
when a conversation has grown past the checkpoint threshold — roughly one turn
in thirty. Summary requests are counted separately from chat requests
everywhere they are reported, because "a long conversation costs more" is only
useful information if you can see how much more.

### Message ordering

`messages.sequence_number` is a per-conversation ordinal allocated as `MAX+1`
inside the writing transaction and protected by
`UNIQUE(conversation_id, sequence_number)`. Ordering never relies on
timestamps, which can tie to the same millisecond; a concurrent writer causes a
retry rather than a silently reordered conversation.

### One source of truth

`DatabaseSession` implements the Agents SDK `Session` protocol directly over
the `messages` table, so the SDK never keeps a second copy of the conversation.
`raw_item` stores the exact SDK item; `role`, `content` and `item_type` are
projections of it for display and future search. Note that tool items
(`function_call`) carry **no role at all**, which is why `role` is nullable.

### Layout

```
app/
  config.py          environment-driven settings (secrets stay here)
  exceptions.py      domain errors -> friendly messages
  cli.py             Phase 2 terminal chat
  providers/         the ONLY vendor-aware code
    registry.py      provider -> Agents SDK Model
    errors.py        openai exceptions -> domain errors
  agents/
    instructions.py  persona + dynamic context block
    bhishma.py       agent factory
    tools.py         memory tools                     (Phase 5)
  sessions/
    database_session.py  Agents SDK Session over our tables
    items.py             SDK item <-> stored row projection
    windowing.py         context-window strategies (Phase 8 plug point)
  database/
    base.py            declarative base, UtcDateTime
    models.py          Conversation, Message
    database.py        engine, session_scope, init
    repositories/      conversations.py, messages.py
  services/
    chat_service.py         one chat turn
    conversation_service.py lifecycle (no LLM calls)
    titles.py               local, deterministic titles
  memory/            manager, extractor, retrieval     (Phase 4)
  api/               FastAPI routers                  (Phase 6)
  schemas/           request/response models
scripts/
  verify_provider.py provider preflight check
```

### Provider notes

Two things are required for Gemini (both handled in `providers/registry.py`):

- `set_default_openai_api("chat_completions")` — Gemini has no Responses API,
  so the SDK's default would 404.
- `set_tracing_disabled(True)` — tracing uploads spans to OpenAI and needs an
  OpenAI key. Set `ENABLE_TRACING=true` only when `LLM_PROVIDER=openai`.

Switching providers is `.env` only:

```env
LLM_PROVIDER=openai       # or: gemini | custom
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4o-mini
```

## Privacy

Local-first. SQLite file under `data/`, nothing leaves the machine except the
message text sent to the model provider. Secrets come from the environment and
are never persisted. Every memory records where it came from
(`user_explicit`, `user_stated`, `auto_extracted`, `ai_inferred`) so an
assistant assumption is never silently promoted to a personal fact.

---

## Semantic memory

Memory retrieval combines two signals, because neither is sufficient alone.
Lexical matching cannot see through paraphrase — "how do I learn best?" shares
no word with "prefers hands-on practical examples". Semantic matching cannot
see exact identity — every sentence about a project looks alike to an
embedding, so a question naming one project will happily surface another.

Vectors are stored locally as packed `float32` in SQLite. There is no vector
database: at personal scale, scoring a few hundred memories in Python takes
milliseconds.

### Embedding a memory

A memory is embedded when it is written and again only when its text changes,
detected by comparing a content hash. Memories created before this existed
need a one-off backfill:

```bash
.venv/Scripts/python.exe -m app.memory.backfill_embeddings --status-only   # report
.venv/Scripts/python.exe -m app.memory.backfill_embeddings                 # run
.venv/Scripts/python.exe -m app.memory.backfill_embeddings --force         # after a model change
```

Safe to interrupt and re-run: what needs embedding is derived from the stored
hash each time. The same operations are in the CLI under **Memories →
Maintenance**, alongside a memory health report, duplicate candidates and
archive candidates.

### What similarity can and cannot decide

Measured on the configured model, cosine similarity between:

| pair | score | |
| --- | --- | --- |
| "prefers practical programming examples" / "learns best through hands-on coding examples" | 0.856 | genuine duplicate |
| "likes Python" / "dis­likes Python" | 0.866 | **contradiction** |
| "does not like Java" / "likes Java" | 0.882 | **contradiction** |

Contradictions score *higher* than real duplicates, so no threshold separates
them. Similarity therefore only ever proposes a pair; whether two memories may
actually be merged is decided by deterministic rules in
`app/memory/semantic.py`. A system that merged on similarity alone would
eventually overwrite "does not like Java" with "likes Java" and call it
deduplication.

### Failure behaviour

Embeddings are an enhancement, never a dependency. If the provider is down,
out of quota, or switched off (`EMBEDDING_PROVIDER=none`), retrieval falls back
to lexical matching and Bhishma keeps working. Readiness does not depend on
embeddings, and startup never triggers a backfill.

### Memory states

| state | meaning |
| --- | --- |
| `active` | used in answers |
| `superseded` | replaced by newer information, kept as history |
| `archived` | still true, but aged out of normal retrieval |
| `inactive` | you asked Bhishma to forget it |

Only `active` memories are ever retrieved. The web interface shows the others
under **Replaced** and **Archived**, and distinguishes *editing* a memory
(fixing wording) from *correcting* one (the fact changed, and the old version
is kept).

---

## Conversation intelligence

A conversation that runs for two hundred messages cannot be sent to the model
in full, and a recent-message window alone eventually drops the thing the
conversation was about. Bhishma compresses the older part of each conversation
into a structured summary and keeps the newest turns raw.

The raw messages are never touched. Everything said is still in `messages`,
still readable, still shown in the interface. The summary is derived state: if
it is wrong, it is regenerated, not repaired.

```
complete stored history
    ├── conversation summary     older material, compressed
    ├── conversation facts       precise details, verbatim
    └── recent turns             raw, never compressed
                +
    relevant personal memories
    structured profile
                ↓
          Bhishma agent
```

### Measured on a 200-message conversation

`python scripts/measure_context.py 200` — offline, no requests:

| | before | after |
| --- | --- | --- |
| messages stored | 200 | 200 |
| raw messages sent | 40 | 21 |
| summary | — | 196 tokens |
| conversation facts | — | 33 tokens |
| context sent | 4,020 tokens | **2,337 tokens** |
| project name from message 1 | **lost** | **available** |
| exact ID from message 1 | **lost** | **available** |

The whole conversation would have cost 19,932 tokens. It costs 2,337, and
carries *more* of what matters than the larger window did.

### Structured, not prose

A paragraph summary is the obvious design and the wrong one: asked to compress
a technical conversation into prose, a small model keeps the narrative and
drops the decision, the constraint and the open question — exactly what
continuing depends on. So the summary has named fields, and decisions carry an
epistemic state:

| state | meaning |
| --- | --- |
| `considered` | floated, not chosen |
| `proposed` | put forward |
| `decided` | the current choice |
| `rejected` | ruled out, kept so it is not re-proposed |

This is what stops "maybe we could use Redis" becoming "Decision: use Redis",
and what makes a reversed decision resolve to the later one instead of leaving
two contradicting choices standing.

### Conversation facts are not memories

| | |
| --- | --- |
| **Conversation fact** | "The failing endpoint is `/api/v1/chat`." |
| **Long-term memory** | "Prefers practical examples." |

The first is true of a debugging session, the second of the person. Facts live
in `conversation_facts`, cascade-delete with their conversation, and are stored
verbatim — an identifier that has been paraphrased is worthless. Nothing in
`app/conversation/` writes to `memories`.

### When summarisation happens

Lazily, at the start of a turn, and only once the unsummarised material passes
`SUMMARY_TRIGGER_TOKENS`. There is no background worker. Doing it after a
completed response would occupy the process for work the user might never need;
doing it before the next turn means one turn in roughly thirty starts a little
slower, and the rest are unaffected. That turn emits an SSE `status` event so
the interface can say what the wait is for.

### Failure behaviour

Summarisation is an enhancement, never a dependency:

* invalid output is refused, and the previous summary and its coverage marker
  are left exactly as they were, so the same range is retried later;
* a provider failure is caught, counted, and the turn proceeds on the recent
  window alone — Phase 8 behaviour;
* `SUMMARY_PROVIDER=none` disables it entirely;
* the coverage marker and the summary are written in one transaction. Marking
  messages as covered without the summary that covers them would erase them
  from every future context, which is the one failure here that could lose
  something.

### Inspecting it

The conversation menu in the sidebar has **Details**, and the CLI has
**Conversations → Conversation context**. Both read stored rows and cost
nothing. `Conversations → Rebuild conversation summary` regenerates one from
the raw messages after a prompt or schema change.

## Backing up the database

Use the script. Never a plain file copy:

```bash
python scripts/backup_db.py [destination]
```

SQLite runs in WAL mode here, so recent commits live in `bhishma.db-wal` and
not yet in the main file. Copying `bhishma.db` on its own gives you a database
missing its newest data — sometimes missing everything, if the schema itself is
still in the log. This is not hypothetical: it is how a day of development
conversation was lost during Phase 8. `scripts/backup_db.py` uses SQLite's
backup API, which takes a consistent snapshot including the log and writes one
self-contained file. `tests/test_backup.py` reproduces the failure so the
reason for the rule stays checked rather than remembered.

---

## Knowledge base

Static Markdown documents **you** write, under `data/`. This is a third store,
deliberately separate from the other two:

| | |
| --- | --- |
| **Conversation history** | what was said, in one conversation |
| **Long-term memory** | facts Bhishma *learned* about you, distilled from conversations |
| **Knowledge base** | documents *you wrote and supplied* |

The distinction is not bookkeeping. A memory is Bhishma's claim about you, so
it carries confidence, supersession and decay — it might be wrong or go stale.
A knowledge document is your own text: true by construction, changed only when
you change the file, and the right response to an edit is to re-read the file
rather than reconcile two competing beliefs.

```
data/**/*.md → discover → read UTF-8 → validate → KnowledgeDocument[]
```

Every `.md` file under `data/` is found recursively. The first sub-directory
becomes the category, so `data/projects/bhishma.md` is `projects`,
`data/career/target-role.md` is `career`, and
`data/learning/python/oop.md` is still `learning` — nesting is for your
convenience, and a flat category vocabulary stays small enough to be useful.
Adding a document requires **no code change**.

```bash
.venv/Scripts/python.exe -m app.cli   # then: 5 (Knowledge base) → 1
```

Three properties are load-bearing and tested:

* **Read-only.** The loader never writes, renames, reformats or creates a file.
  Your `data/` folder is the source of truth.
* **Stable identifiers.** `relative_path` is POSIX-style and relative to the
  root — `projects/bhishma.md`, never a backslash and never an absolute path,
  so an identifier persisted on Windows still matches on Linux.
* **Deterministic hashing.** `content_hash` is SHA-256 over content with line
  endings normalised, so the same document hashes identically on either
  platform and a CRLF checkout does not report the whole base as changed.
  Python's built-in `hash()` would not do: it is randomised per process.

A bad file costs you that file and nothing else. Empty and whitespace-only
documents are skipped and reported; invalid UTF-8, unreadable files and
anything resolving outside the root are recorded as structured errors rather
than raised as tracebacks. Note that `data/` also holds `bhishma.db` — only
supported document extensions are read, so the database is never a candidate,
and there is a test that says so.

### Chunking

Documents are split into retrievable sections by Markdown structure, because
headings already encode where a document's meaning changes — far better than
slicing at a character count.

```
KnowledgeDocument → parse structure → KnowledgeChunk[]
```

Parsing is a hand-written line scanner rather than a Markdown library: this
layer needs structure, never rendering, and a parser that emits HTML would be
a dependency bought for the one thing we must not do. The cases a naive
`startswith("#")` gets wrong are handled explicitly — a `#` inside a code
fence, setext (underlined) headings, and `---` meaning front matter, a
thematic break or a setext H2 depending on context.

Four rules shape the result:

| rule | behaviour |
| --- | --- |
| Empty sections | produce no chunk, but stay in their children's heading path |
| H1 preamble | merges into the first descendant, unless substantial enough to stand alone |
| Tiny sections | merge into a **descendant** only — never a sibling, which would file text under the wrong heading |
| Oversized sections | split at paragraphs, then sentences, then (recorded) mid-text |

Code fences and tables are atomic. If one alone exceeds the maximum it is
emitted oversized with a note, because half a code block is worse than a large
chunk.

Each chunk carries `document_hash` *and* `chunk_hash`: the first answers "did
this file change?", the second "which sections changed?" — which is what will
let the next step re-embed three sections instead of nine documents. The
heading path is hashed alongside the body, because renaming a section from
"Considered" to "Rejected" reverses its meaning without touching a byte of it.

`chunk_id` is deterministic but *not* content-addressed, and is scoped to the
heading path rather than the document-wide index — so inserting a section at
the top does not invalidate the id of every chunk below it.

### The persistent index

```
KnowledgeChunk[] → diff against the database → embed only what changed
```

Three tables, `knowledge_documents → knowledge_chunks → knowledge_embeddings`,
cascading on delete. Separate from `memory_embeddings` on purpose: a memory
vector follows a fact that decays and is superseded, a knowledge vector follows
a file on disk, and merging them would make "re-embed all knowledge" a
dangerous operation instead of a routine one.

Sync compares the filesystem to the index and classifies every document and
chunk as new, changed, unchanged or stale:

| Situation | What happens |
|---|---|
| `document_hash` unchanged | the document is unchanged; its chunks are still diffed, which costs nothing and repairs a damaged index |
| same `chunk_id`, same `chunk_hash` | unchanged — the existing vector is kept |
| same `chunk_id`, new `chunk_hash` | the section was edited; re-embed just that chunk |
| new `chunk_id` | a new section; embed it |
| `chunk_id` gone from the file | stale; the chunk and its vector are deleted |
| file deleted, or emptied | the document, its chunks and its vectors are removed |
| file present but unreadable | the last good index is **kept**, and the error reported |

That last row is deliberate. A lock, a half-finished save or a bad byte is not
the same as "the user deleted this", and treating it as one would destroy
knowledge that is still on disk.

A vector is regenerated without the source changing when it is missing, when
its `content_hash` no longer matches the chunk, when its blob is the wrong
length, or when the provider, model or dimensions no longer match the active
configuration — so changing `EMBEDDING_MODEL` invalidates the old vectors
rather than silently comparing across two spaces.

What gets embedded is `contextual_content`, not the bare body: a chunk reading
just `Bhishma` means nothing, while the same text under `Document: bhishma /
Section: Bhishma AI Assistant > Project Name` does.

```
.venv/Scripts/python.exe -m app.cli   # then: 5 (Knowledge base) → 5 (Sync index)
```

Sync always shows a dry run first and asks before spending anything. It is
never automatic — not at startup, not on a chat turn, not on a timer — because
it is the only part of Bhishma that consumes embedding quota. Running it twice
in a row makes zero requests the second time.

Chat behaviour is unchanged.

### Retrieval

```
query -> one embedding request -> semantic + lexical + metadata -> ranked chunks
```

Three signals, because each fails where the others hold. Semantic sees through
paraphrase but cannot tell `35658` from `35662`. Lexical keeps names, routes
and versions exact but scores zero on any question phrased differently from
the document. Metadata sees what neither can: which file a chunk lives in, and
whether it is two tokens long or two hundred.

The default weights are 0.55 / 0.30 / 0.15, configurable, and normalised by
their total so raising one lowers the others without rebalancing the rest.

| Behaviour | Why |
|---|---|
| Raw cosine is never used directly | on this model unrelated text still scores ~0.5; the rescale maps the observed window onto 0–1 |
| Punctuation is preserved | `Next.js`, `C++`, `/api/v1/chat/stream` and `gemini-embedding-001` are single tokens, matched exactly |
| A separate stopword list | the memory list drops *learning, prefers, use, project* — in this corpus those are the question |
| Short chunks have their semantic score damped | a two-token section is trivially close to any query naming its one word; its own heading lifts the damping |
| A query-signal gate, distinct from the score threshold | length and depth give every chunk a baseline, which alone would make every chunk an answer to every question |
| Weights renormalise, never zero out | otherwise an embedding outage would look like an empty knowledge base |

Search is deterministic, ties break on source path then chunk index, and
nothing here calls a chat model — no LLM reranking, which would undo the whole
reason the index is incremental.

```
.venv/Scripts/python.exe -m app.cli   # then: 5 (Knowledge base) -> 8 (Search knowledge)
```

Lexical-only mode is offered explicitly and makes **zero** API calls, which is
the groundwork for answering from knowledge when chat quota is exhausted. On
the real index it reaches 16/17 top-1 against 17/17 for hybrid.

### In a chat turn

Retrieval runs once per turn, during context preparation, and the ranked
results are handed to the context builder — so knowledge competes for the
token budget rather than being appended after it was already spent.

```
user message
  -> deterministic memory command   (may settle the turn outright)
  -> capability routing             (local; decides which of the next two run)
  -> memory retrieval               (only if routed to MEMORY)
  -> knowledge retrieval            (only if routed to RAG; one embedding request)
  -> summary / facts / recent history
  -> context budget
  -> Gemini, with only the tools routing selected
```

See [Capability routing and tools](#capability-routing-and-tools).

The budget gained a knowledge share of 0.16, with the rest rescaled so the
existing give-back mechanism reproduces the previous proportions on a turn
that retrieves nothing: recent still lands at 45%. A turn with no relevant
documents behaves exactly as it did before.

Knowledge is fenced separately from memory, and the distinction is the point:

```
<user_memory>     something Bhishma inferred; may be stale or wrong
<user_knowledge>  something the user wrote; citable by path and line
```

When they disagree the prompt says outright which wins — current message,
then document, then conversation facts, then memory — because a model should
not have to infer authority from prompt order. A conflicting memory row is
never rewritten: deciding a stored fact is wrong is a lifecycle decision, not
something a search result makes.

Retrieval is skipped, at no cost, for greetings, for messages a deterministic
memory command already settled, and for queries with nothing to match on —
"What is 2 + 2?" reduces to two bare digits, while "35658" is an identifier
and still searches.

| Situation | Behaviour |
|---|---|
| Embedding quota exhausted | falls back to lexical; chat answers normally |
| A vector is missing or corrupt | that chunk ranks lexically; the turn continues |
| The index is empty or never synced | the turn answers as it did before Step 6 |
| Markdown edited without a sync | the indexed version is used; chat never syncs |

Cost is one embedding request and one chat request; a repeated question in the
same process costs zero embedding requests.

```
.venv/Scripts/python.exe -m app.cli --debug   # per-turn knowledge diagnostics
```

---

## Scope guard

Bhishma is one person's assistant, not a general chatbot. Before anything is
retrieved, a local guard asks whether the request concerns the user at all.

```
user message
     |
 scope guard            local, deterministic, free
     |
  related to the user?
     |            \
    yes            no
     |              \
 capability          the standard reply, and nothing else:
 routing             no memory query, no embedding, no tool,
                     no request to Gemini
```

A refusal is one short line, and it is stored as a normal turn:

> I'm Bhishma, your personal AI assistant. I only answer questions related to
> you, your work, projects, learning, goals, or information you've shared with
> me.

**Scope is not capability.** "Explain chunking for the RAG I'm learning" is in
scope *and* answered from general knowledge with no retrieval at all. The two
decisions run in order and never substitute for each other.

| Request | Scope | Why |
|---|---|---|
| What is my education? | in | first person |
| What projects has Pavan worked on? | in | names the user |
| Explain chunking / Teach me RAG | in | a topic in your own documents, or your learning |
| Explain recursion / Why is the sky blue? | in | general support, not another world |
| What is the capital of France? | out | geography |
| Who won yesterday's football match? | out | sport |
| Write a story about a dragon | out | fiction |
| What is the weather in Tokyo? | out | live data with nothing tying it to you |
| "I'm visiting Tokyo" → "What's the weather there?" | in | the conversation makes it yours |

**Which error is expensive.** Wrongly refusing a genuine follow-up makes the
assistant useless; wrongly answering one extra general question costs a single
request. So the guard demands positive evidence that a request belongs to
another world — geography, politics, sport, celebrity, fiction, cooking,
trivia, or live data with no connection to you — and lets everything else
through. Evidence that keeps a request in scope comes from three local places:
the message itself, the last few messages, and the vocabulary of your own
documents and memories. Stored memories are consulted only as a last resort,
when a request otherwise looks unrelated.

`SCOPE_GUARD_ENABLED=false` answers everything, as before.

---

## Capability routing and tools

Once a request is in scope, the turn decides what it needs, and uses only that:

```
                     user message
                          |
                 capability routing          local, deterministic, free
                          |
     +-----------+--------+---------+-------------+
     |           |                  |             |
 DIRECT_LLM    MEMORY              RAG          TOOLS
 nothing     stored facts    your documents  live data, exact
 retrieved   about you       (hybrid search) calculation, actions
     |           |                  |             |
     +-----------+--------+---------+-------------+
                          |
             relevant context only + selected tool schemas
                          |
                       Gemini  <---------+
                          |              |
                 needs a tool? --yes--> run tool, return structured result
                          |
                          no
                          |
                     final answer
```

Capabilities are decided independently, not as a fallback chain, so a turn can
combine them: "Based on my Lumen project, find current AI news" is RAG + TOOLS.

| Request | Route | Why |
|---|---|---|
| What is recursion? / What is 2 + 2? | DIRECT_LLM | nothing about the user, nothing live |
| What projects has Pavan worked on? | RAG | names the user, whose name a profile document states |
| What is PrivyStays? | RAG | names a document in `projects/` |
| What does `/api/v1/chat/stream` do? | RAG | an identifier that appears in the documents |
| What was my project codename? | MEMORY | its terms live in stored memories, not documents |
| Remember that ... | MEMORY | deterministic command, no retrieval |
| What is the temperature in Tokyo right now? | TOOLS | live weather |
| Calculate 18% GST on 12,000 | TOOLS | exact arithmetic |
| What do you know about me? | MEMORY + RAG | about the user, nothing specific to match |

**Why no model decides this.** Asking Gemini "should I search?" would make
every message two chat requests and still be less predictable than rules a
test can pin. Routing reads only local vocabulary — document names, the name
in your profile documents, identifiers in your files, words in your stored
memories — and never calls a provider. The semantic part of retrieval still
happens, after routing has decided it is worth doing.

**What it saves.** A general question makes no memory query, no embedding
request and carries no tool schemas. Memory tools are offered only on memory
turns; each live tool only when the request needs it.

### Tools

| Tool | Provider | Needs |
|---|---|---|
| `calculate` | local `Decimal` arithmetic, parsed with `ast` — never `eval` | nothing |
| `get_current_time` | local clock, IANA zones via `tzdata` | nothing |
| `get_current_weather` | Open-Meteo (the place name is sent to it) | nothing |
| `web_search` | Tavily | `TAVILY_API_KEY` |
| bookings, email, calendar | none yet | recognised, reported as unavailable |

Every tool call returns a `ToolResult` with a `status` of `ok`, `error`,
`timeout`, `unavailable` or `budget_exhausted`. A failed call carries no data,
so there is nothing for the model to repeat as fact, and it never fails the
turn. Calls are capped by `MAX_EXTERNAL_TOOL_CALLS_PER_TURN` (separate from the
memory budget), each by `TOOL_TIMEOUT_SECONDS`, and the whole loop by
`MAX_AGENT_TURNS`.

When a request needs something Bhishma does not have — web search without a
key, or any booking — the prompt says so plainly, and the model is told to
state the limitation rather than answer from training data as if it were live.

### Grounding

Every prompt carries three evidence rules: related information is not proof;
if nothing says a claim about the user is true, answer that there is no
information indicating it; and training knowledge is never presented as
current weather, news, prices or availability.

### Inspecting a route

```
[capabilities: RAG]
[routing: user_name]
[memory: skipped (not_required)]
[knowledge: 3 of 5 chunks injected, 412 tokens, hybrid]
[tool calls: none]
```

`--debug` in the CLI prints this per turn. `CAPABILITY_ROUTING_ENABLED=false`
restores the previous always-retrieve behaviour, with no external tools.
