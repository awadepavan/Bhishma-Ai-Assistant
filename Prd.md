# Bhishma AI — Product Requirements Document

## Document Information

| | |
|---|---|
| **Product** | Bhishma AI |
| **Product type** | Private personal AI assistant, single user |
| **Status** | Active development; the system described here is built and running |
| **Document purpose** | Product and system requirements |
| **Companion document** | [`Skills.md`](Skills.md) — what each capability does, when it is used, and how to add another |
| **Source of truth** | The codebase. Where this document and the code disagree, the code is right and this document is a bug |
| **Last verified against** | `app/`, `tests/` (1,157 selected backend tests), `frontend/` (150 tests) |

This document should evolve with the product. Every requirement below carries an
implementation status, and a change that alters behaviour is expected to update
the requirement, its status and its acceptance criteria in the same commit.

### How the two documents differ

```text
Prd.md     what we are building, why, and what it must satisfy
Skills.md  what Bhishma can do right now, and the rules for using and extending it
```

Architecture rationale, request flow and requirements live here. Per-skill
operating rules, failure behaviour and the "adding a skill" procedure live in
`Skills.md`. Setup, running, and the long-form engineering narrative live in
[`README.md`](README.md). None of the three repeats another.

### Status markers

| Marker | Meaning |
|---|---|
| ✅ Implemented | In the code, covered by tests |
| 🟡 Partial | Works, with a stated limitation |
| 🔵 Planned | Intended, not built |
| ❌ Not Implemented | Recognised by the system but deliberately absent |

---

## Table of contents

1. [Product overview](#1-product-overview)
2. [Problem statement](#2-problem-statement)
3. [Product vision](#3-product-vision)
4. [Product principles](#4-product-principles)
5. [Target user](#5-target-user)
6. [Core use cases](#6-core-use-cases)
7. [Scope guard](#7-scope-guard)
8. [Capability architecture](#8-capability-architecture)
9. [Scope vs capability](#9-scope-vs-capability)
10. [Request lifecycle](#10-request-lifecycle)
11. [LLM provider](#11-llm-provider)
12. [Prompting architecture](#12-prompting-architecture)
13. [Memory system](#13-memory-system)
14. [Memory vs conversation vs knowledge](#14-memory-vs-conversation-vs-knowledge)
15. [RAG system](#15-rag-system)
16. [Tools](#16-tools)
17. [Agent loop](#17-agent-loop)
18. [Pydantic](#18-pydantic)
19. [Conversation system](#19-conversation-system)
20. [Context assembly](#20-context-assembly)
21. [Grounding and hallucination protection](#21-grounding-and-hallucination-protection)
22. [Source precedence](#22-source-precedence)
23. [Functional requirements](#23-functional-requirements)
24. [Non-functional requirements](#24-non-functional-requirements)
25. [Error handling](#25-error-handling)
26. [Security and privacy](#26-security-and-privacy)
27. [Performance and cost](#27-performance-and-cost)
28. [Diagnostics and observability](#28-diagnostics-and-observability)
29. [Testing strategy](#29-testing-strategy)
30. [Acceptance criteria](#30-acceptance-criteria)
31. [Data model](#31-data-model)
32. [Configuration](#32-configuration)
33. [Current limitations](#33-current-limitations)
34. [Roadmap](#34-roadmap)
35. [Definition of done](#35-definition-of-done)

---

## 1. Product overview

Bhishma is a personal AI assistant for **one specific person**, not an
unrestricted general-purpose chatbot. It runs locally: a Python/FastAPI backend,
a SQLite database, a Next.js web interface and a terminal client, talking to a
hosted model through one replaceable provider boundary.

Conceptually it is:

```text
General reasoning
+ Personal memory            (durable facts, across conversations)
+ Personal knowledge / RAG   (the user's own Markdown documents)
+ Tools / live information   (calculation, time, weather, web search)
+ Conversation context       (this chat's history, summary and facts)
+ Agentic orchestration      (which of the above this turn actually needs)
```

The last line is the product. Every one of those capabilities existed before
this architecture; what Bhishma adds is deciding, **per turn and without asking
a model**, which of them the request needs — and doing no work for the rest.

Two decisions gate every turn, and they are deliberately separate:

```text
scope       "is this request about the user's world at all?"
capability  "what do I need in order to answer it?"
```

---

## 2. Problem statement

- A general LLM knows nothing about the user's private projects, documents,
  decisions or preferences.
- Conversation context is temporary. Close the tab and the assistant forgets.
- Static knowledge and dynamic memory are different things. A document the user
  wrote is citable; a fact the assistant inferred may be stale or wrong. Merging
  them erases the distinction an honest answer depends on.
- Model knowledge is not live information. Training data cannot supply today's
  weather, this week's release or a current price.
- Injecting everything known about the user into every request is noise. A
  question about recursion answered with the user's learning preferences
  attached is worse, not better.
- Calling every capability on every message costs latency and quota. On a
  free-tier key, an unnecessary embedding request per turn is a real budget.
- A hallucinated personal fact is uniquely harmful: the user has no way to tell
  it apart from something they actually said.
- A personal assistant should know when a question has nothing to do with its
  user — and should say so cheaply, rather than becoming a worse general
  chatbot than the model it sits on top of.

---

## 3. Product vision

> Bhishma should become a context-aware personal AI assistant that understands
> the user's work, projects, learning, goals and preferences; retrieves relevant
> personal knowledge when it is needed; remembers what is worth remembering;
> uses external tools for live information and actions; and avoids unnecessary
> retrieval, embedding and tool usage.

Sections 33 and 34 state honestly how far that is from today.

---

## 4. Product principles

### Personal first
Bhishma exists for one person. Unrelated requests are declined by design (§7),
not answered badly.

### Relevant context only
Retrieval injects only what the current message actually touches. The memory
block is built with `require_text_match`; the knowledge block must pass a
query-signal gate that is separate from the score threshold.

### Capability-aware
Each turn decides what it needs before doing any of it. DIRECT_LLM, MEMORY, RAG
and TOOLS are chosen independently and can combine.

### Deterministic first
If a rule can decide it, a model should not. Scope, routing, memory commands and
conversation titles are all local Python. A router LLM would double the request
count per turn and be less predictable than rules a test can pin.

### Grounded
A personal claim requires evidence from the current message, provided context,
the user's documents or a tool result. Related information is not proof.

### Live means live
Current information requires a live source. Training knowledge is never
presented as today's weather, news, prices or availability.

### Degrade, never fail
A dead embedding provider, a corrupt vector, an unreachable tool, a missing
index: the turn still answers, with less. Scope, routing and retrieval each catch
their own exceptions and fall back rather than failing the reply.

### Modular
Memory, RAG, tools and providers are separable. Only `app/providers/registry.py`
and `app/embeddings/provider.py` know a model vendor exists.

### Explainable
Every decision leaves a reason code. `--debug` and the diagnostics payload say
which capabilities ran and why, in codes only — never message text.

---

## 5. Target user

One person: the owner of the running instance. Everything the project states
about them comes from their own `data/` documents and stored memories; this
document invents nothing further.

What the architecture assumes:

- **Single user.** There is a `DEFAULT_USER_ID` and a `user_profiles` row, but no
  accounts, authentication, sharing or multi-tenancy. Identity is injected from
  the run context and is never a tool or API parameter.
- **Self-hosted.** Local SQLite, local documents, a provider key in `.env`.
- **Cost-constrained.** The design target is a free-tier key, which is why the
  cost of every turn type is a stated requirement (§27).
- **Technical.** The user writes their own Markdown knowledge base and reads
  diagnostics.

---

## 6. Core use cases

| # | Use case | Example | Capabilities | Status |
|---|---|---|---|---|
| 1 | Personal recall | "What was the codename I asked you to remember?" | MEMORY | ✅ |
| 2 | Document grounding | "What projects have I worked on?" | RAG | ✅ |
| 3 | Learning assistance | "Explain few-shot prompting for what I'm learning." | DIRECT_LLM | ✅ |
| 4 | Project assistance | "How should I improve Bhishma's architecture?" | RAG (+ DIRECT_LLM) | ✅ |
| 5 | Explicit memory write | "Remember that my test project is called Blue Mango." | MEMORY, deterministic | ✅ |
| 6 | Explicit forget | "Forget my Python preference." | MEMORY, deterministic when unambiguous | ✅ |
| 7 | Live information | "What's the weather in the city I'm visiting?" | TOOLS | ✅ |
| 8 | Exact computation | "Calculate 18% GST on 12,000." | TOOLS | ✅ |
| 9 | Memory + RAG | "Based on what you remember about my goal, which of my projects fits?" | MEMORY + RAG | ✅ |
| 10 | RAG + web | "Based on my current AI project, find recent developments." | RAG + TOOLS | 🟡 needs `TAVILY_API_KEY` |
| 11 | Memory + tool | "Check the weather for the destination I told you about." | MEMORY + TOOLS | 🟡 depends on conversation or memory evidence for scope |
| 12 | Out-of-scope refusal | "What is the capital of France?" | none | ✅ |
| 13 | External actions | "Book the villa for Friday." | TOOLS group `actions` | ❌ recognised, reported unavailable |

Combinations are genuine: `CapabilityDecision` carries independent booleans, not
a chain. `tests/test_capability_router.py` pins the matrix.

---

## 7. Scope guard

**Status: ✅ Implemented.** `app/capabilities/scope.py`, wired in
`app/agents/orchestration.py` and `app/services/chat_service.py`.

```text
User Request
 ↓
Scope Decision   (local: message text, last 6 messages, local vocabulary)
 ↓
IN_SCOPE      →  capability decision
OUT_OF_SCOPE  →  fixed refusal, stored as a normal turn, zero provider cost
```

### IN_SCOPE

Requests meaningfully related to the user: their work, projects, learning,
career, goals, preferences, plans, decisions, tasks, this conversation, their
personal knowledge — **and general questions that support any of those**.
"Explain recursion" is in scope: a learning assistant that refuses it is broken.

### OUT_OF_SCOPE

Only on positive evidence of another world. The guard is a narrow,
high-precision refusal, not a membership test, because **a false rejection is far
more expensive than a false acceptance**. Five categories, each a regex in
`OUT_OF_DOMAIN`:

| Category | Examples caught |
|---|---|
| `geography_or_civics` | "capital of…", "president of…", "population of…" |
| `history_or_trivia` | "history of…", "who invented…", "when was … born" |
| `sport_or_entertainment` | "who won…", football, movies, celebrities |
| `creative_request` | "write me a story/poem/joke", "about a dragon" |
| `cooking_or_lifestyle` | recipes, horoscopes, lottery numbers |

Plus one non-category rule: a **live** request (weather, web search, actions)
with nothing connecting it to the user is `live_request_without_context`. "What
is the weather in Tokyo?" on its own is a weather app.

### Evidence, and its strength

`ScopeGuard._evidence` returns the first reason a request belongs to the user:

| Evidence | Source | Strength |
|---|---|---|
| `memory_command` | a parsed remember / forget / update | strong |
| `personal_reference` | first person, a document cue, or recall addressed to Bhishma | strong |
| `user_subject` | names the user, one of their projects, or an identifier from their files | strong |
| `conversation_continuity` | anaphora or vocabulary shared with the last 6 messages | strong |
| `about_the_assistant` | "what can you do?" | strong |
| `known_topic` | a word shared with the knowledge base | weak |
| `remembered_topic` | a word shared with stored memories | weak |

**Strong evidence overturns a category. Weak evidence cannot.** This distinction
was added after a live run let "write a random story about a dragon" through
because one stored memory happened to share a word. A fiction request is never
the user's work, however familiar its vocabulary. Weak evidence rescues exactly
one thing — a live request — because "the weather in Tokyo" really does become
theirs once Tokyo is something they mentioned.

Memory vocabulary is queried **only** for a live request with no other evidence:
the one case where a stored fact could change the answer.

### Contextual scope

```text
"I'm planning a trip to Tokyo."     → in scope (personal_reference)
"What's the weather there?"         → in scope (conversation_continuity)
```

`CONVERSATION_WINDOW = 6`, configurable as `SCOPE_HISTORY_MESSAGES`. Small on
purpose: a topic three subjects ago should not keep an unrelated question alive.

### The refusal

One sentence, `SCOPE_RESPONSE`:

> I'm Bhishma, your personal AI assistant. I only answer questions related to
> you, your work, projects, learning, goals, or information you've shared with me.

It is persisted through `DatabaseSession.add_items` as a normal assistant turn,
so the conversation never shows a question with no answer — and no model,
embedding or tool request is made. The streaming path yields it word by word so
the client renders it like any other reply.

### Second layer, not the only layer

`SCOPE_POLICY` and `SCOPE_EXAMPLES` in `app/agents/instructions.py` repeat the
rule to the model. That is a backstop for what a deterministic guard lets
through — **not** the implementation. The enforcing decision is Python.

---

## 8. Capability architecture

**Status: ✅ Implemented.** `app/capabilities/`.

```text
DIRECT_LLM   general reasoning and stable knowledge
MEMORY       durable personal facts stored across conversations
RAG          passages from the user's own Markdown documents
TOOLS        live data, exact computation, external actions
```

### DIRECT_LLM

Not so much selected as left over: `use_direct_llm` is a `@computed_field` that
is true when memory, RAG and tools are all false. This makes the four flags
structurally incapable of contradicting each other.

### MEMORY

Selected when the message is a memory command, refers back to something told to
Bhishma, states something durable in the first person, corrects a stored fact, or
is a personal question whose terms live in stored memories.

### RAG

Selected when the message is **anchored** in the user's documents — it names the
user, one of their projects, or a specific identifier from their files — or is a
personal question whose terms live in the knowledge base.

### TOOLS

Selected from message intent alone (`app/capabilities/signals.py`), per group:
`calculator`, `clock`, `weather`, `web_search`, `actions`. A group the request
needs but the deployment does not have lands in `unavailable_tools`, which the
prompt then declares so the model says it cannot, rather than inventing a result.

### How memory and RAG are separated

For a first-person question with no document anchor, `decide()` compares the
message's token overlap with each store's vocabulary and applies
`DOMINANCE = 0.5`: one store must beat the other by half the message before it
wins alone. A tie selects **both**, because searching two stores costs a database
query while guessing wrong costs the answer.

### Anchoring is deliberately conservative

`is_specific_identifier` exists because the user's documents mention "AI",
"FastAPI" and "Next.js" — and so does every general question about them. Only
digit strings of length ≥ 5, strings containing `/` or `_`, or 4+ characters
containing a digit may anchor RAG. Found live, where "Search today's AI news"
anchored through `ai` and "12,000" anchored through `000`.

The assistant's own name is also the name of one of the user's projects, so
`bhishma` anchors only when the message carries a project cue (`_PROJECT_CUES`)
or a document cue.

---

## 9. Scope vs capability

Two questions, two answers, never conflated.

| Request | Scope | Reason code | Capability |
|---|---|---|---|
| "Explain recursion for my Python learning." | IN_SCOPE | `personal_reference` | DIRECT_LLM |
| "What projects have I worked on?" | IN_SCOPE | `personal_reference` | RAG (+ MEMORY on a tie) |
| "What was my project codename?" | IN_SCOPE | `personal_reference` | MEMORY |
| "Remember that I prefer Python." | IN_SCOPE | `memory_command` | MEMORY, handled in Python |
| "I'm visiting Tokyo." → "Weather there?" | IN_SCOPE | `conversation_continuity` | TOOLS (weather) |
| "What is the capital of France?" | OUT_OF_SCOPE | `geography_or_civics` | none — no model request |
| "What's the weather in Tokyo?" (cold start) | OUT_OF_SCOPE | `live_request_without_context` | none |

An in-scope request may need nothing but general knowledge. That is the most
common outcome, and the cheapest one.

---

## 10. Request lifecycle

**Verified against** `app/services/chat_service.py::_prepare`,
`app/agents/orchestration.py::prepare_context` and `app/agents/bhishma.py`.

```mermaid
flowchart TD
    A[User message<br/>HTTP or CLI] --> B[Validate, resolve conversation,<br/>derive title locally]
    B --> C[Read last 6 message texts<br/>for scope vocabulary]
    C --> D[parse_command<br/>remember / forget / update]
    D --> E{Scope guard}
    E -->|OUT_OF_SCOPE| F[Fixed refusal<br/>persisted as a normal turn]
    F --> G((End: 0 model requests))
    E -->|IN_SCOPE| H[Execute memory command<br/>deterministically, if any]
    H --> I[Capability routing<br/>local vocabulary, no model call]
    I --> J{use_memory?}
    I --> K{use_rag?}
    I --> L[tool_groups + unavailable_tools]
    J -->|yes| M[Memory retrieval<br/>hybrid: 1 query embedding]
    J -->|no| M2[skipped: not_required]
    K -->|yes| N[Knowledge retrieval<br/>1 query embedding]
    K -->|no| N2[skipped: not_required]
    M --> O[Context builder<br/>token budget per section]
    M2 --> O
    N --> O
    N2 --> O
    L --> P
    O --> P[dynamic_instructions<br/>assembles the prompt for THIS turn]
    P --> Q[Runner.run / run_streamed]
    Q --> R[Gemini]
    R --> S{Tool call?}
    S -->|yes, and tool is_enabled| T[run_external_tool<br/>budget, timeout, envelope]
    T --> R
    S -->|no| U[Final answer]
    U --> V[Session persists both messages<br/>diagnostics recorded]
```

### Does it match the target architecture?

Yes, with three clarifications the abstract diagram hides:

1. **Scope runs before everything that costs**, including before the context
   builder — because assembling context can trigger summary maintenance, which is
   itself a provider request.
2. **DIRECT_LLM is not a branch.** It is what remains when nothing else was
   selected; there is no separate path for it.
3. **Tools are not fetched into context before the model.** Memory and RAG are
   pre-fetched into the prompt; tools are *offered* to the model and called
   mid-run. That is why a tool turn costs two chat requests and a RAG turn costs
   one.

### Two ordering facts worth knowing

- The memory **command** layer runs after scope but before routing, so
  "remember that…" is already done when the model is called, and the prompt says
  so to prevent a duplicate write.
- Knowledge retrieval runs **last** in `prepare_context`, after the command
  layer, so a turn already settled deterministically does not spend an embedding
  request searching documents for it.

---

## 11. LLM provider

**Status: ✅ Implemented.** `app/providers/registry.py`, `app/config.py`.

Everything that knows a specific vendor exists lives in two modules
(`providers/registry.py` for chat, `embeddings/provider.py` for vectors). The
rest of the application only ever sees an Agents-SDK `Model` object, so changing
provider is an `.env` change.

```text
Settings (pydantic-settings)
   ↓ resolve_provider_config()  → ProviderConfig(name, api_key, base_url, chat_model, embedding_model)
   ↓ build_client()             → AsyncOpenAI(base_url, timeout, max_retries)
   ↓ configure_runtime()        → set_default_openai_api("chat_completions"); tracing off
   ↓ build_model()              → OpenAIChatCompletionsModel
```

| Provider | Selected by | Credentials |
|---|---|---|
| `gemini` (default) | `LLM_PROVIDER=gemini` | `GEMINI_API_KEY` |
| `openai` | `LLM_PROVIDER=openai` | `OPENAI_API_KEY` |
| `custom` | any OpenAI-compatible endpoint | `CUSTOM_API_KEY`, `CUSTOM_BASE_URL`, `CUSTOM_MODEL` |

Gemini is reached through its **OpenAI-compatible endpoint**
(`…/v1beta/openai/`). Two consequences are handled explicitly in
`configure_runtime`:

- Gemini exposes Chat Completions, not the Responses API, so the SDK default must
  be switched or every call 404s.
- SDK tracing uploads spans to OpenAI and needs an OpenAI key, so it is off
  unless `ENABLE_TRACING` is set.

Model defaults (`app/config.py`): chat `gemini-3.5-flash-lite`, embeddings
`gemini-embedding-001` at 768 dimensions (Matryoshka truncation, re-normalised —
3 KB per stored vector instead of 12 KB). A "lite" chat model is the default
deliberately: no hidden reasoning-token overhead, and a far larger free-tier
daily quota.

**Key handling.** `SecretStr` throughout. Keys live only in `.env` and in memory,
are never persisted, never logged, and never reach the browser — the frontend
talks only to the FastAPI backend. A `model_validator` fails at startup, not at
the first API call, when the selected provider's credentials are missing.

---

## 12. Prompting architecture

**Status: ✅ Implemented.** `app/agents/instructions.py` — the single place to
edit Bhishma's system prompt.

The prompt is **assembled per run** by `dynamic_instructions`, which the Agent is
constructed with as a callable. One `Agent` object therefore serves every turn
while each turn receives only its own instructions and context.

| Layer | Constant | Always present? |
|---|---|---|
| Persona | `IDENTITY` | yes |
| Behaviour (zero-shot) | `BEHAVIOUR` | yes |
| Scope policy + examples | `SCOPE_POLICY`, `SCOPE_EXAMPLES` | yes |
| Decision policy | `DECISION_POLICY` | yes |
| Personal-context handling | `PERSONAL_CONTEXT` | yes |
| Memory tool rules + few-shot | `TOOL_RULES`, `TOOL_EXAMPLES` | only when memory is routed |
| Capability few-shot | `CAPABILITY_EXAMPLES` | yes |
| Accuracy and untrusted data | `SAFETY` | yes |
| Evidence and currency | `GROUNDING` | yes |
| Runtime date and time | inline | yes |
| Live tool rules | `live_tool_rules(groups)` | only for this turn's tool groups |
| Unavailable capability notice | `unavailable_notice(groups)` | only when a needed group is missing |
| Memory-action status | inline | only after a deterministic command |
| Conversation rules + block | `CONVERSATION_CONTEXT_RULES` | only with a summary or facts |
| Profile line | inline | only when set |
| Memory block | `<user_memory>` | only when retrieved |
| Knowledge rules + block | `KNOWLEDGE_CONTEXT_RULES`, `<user_knowledge>` | only when retrieved |
| Source precedence | `SOURCE_PRECEDENCE` | only when memory **and** knowledge are both present |

Prompt length is controlled on purpose: repeating a rule across sections
measurably reduces instruction-following on a small model. The assembled prompt
measures roughly 1,170 tokens on a direct turn and roughly 1,680 with memory
rules and a memory block, which is what `INSTRUCTION_RESERVE_TOKENS = 1800` in
`app/conversation/budget.py` reserves.

**Chain of thought.** `DECISION_POLICY` instructs the model not to expose private
internal reasoning. Nothing in the application requests, stores or renders hidden
reasoning, and no requirement here depends on it.

---

## 13. Memory system

**Status: ✅ Implemented.** `app/memory/`, `app/agents/memory_tools.py`.

Four stores, kept apart:

| Store | Tables | Crosses conversations? |
|---|---|---|
| Conversations and messages | `conversations`, `messages` | no |
| Long-term memories | `memories`, `memory_embeddings` | **yes** |
| Conversation summaries and facts | `conversation_summaries`, `conversation_facts` | no |
| Structured profile | `user_profiles` | yes |

### Writing

Three paths:

1. **Deterministic commands** ✅ — `app/memory/commands.py` matches a short list
   of high-confidence phrasings ("remember that…", "don't forget…", "forget
   about…", "update my … to …") and `apply_explicit_command` carries them out in
   Python *before* the model runs. A missed command costs nothing; a wrongly
   parsed one would corrupt memory, so the patterns stay narrow.
2. **Memory tools** ✅ — the model may write through `remember_information`,
   `update_memory` and `forget_memory`, bounded by
   `MAX_MEMORY_TOOL_CALLS_PER_TURN`.
3. **Manual** ✅ — CLI and `POST /api/v1/memories`, recorded as `manual_profile`.

**Automatic extraction is ❌ Not Implemented.** `MemorySource.automatic_extraction`
and a grounding check for it exist in `app/memory/service.py`, and
`GEMINI_EXTRACTION_MODEL` exists in settings, but **no pipeline writes memories
with that source**. Nothing mines conversations for facts in the background.

### Duplicate and contradiction protection ✅

- A unique index on active normalised content.
- Lexical near-duplicate detection (`app/memory/normalization.py`, `matching.py`).
- Semantic twin proposal via embeddings, **then** a deterministic verdict in
  `app/memory/semantic.py`. Measured on the configured model, "likes Python" vs
  "dislikes Python" scores 0.866 while a genuine restatement scores 0.856 — the
  contradiction scores *higher*. No threshold separates them, so similarity may
  only ever *propose* a merge; polarity and subject rules decide it.
- A correction **supersedes**: the old memory moves to `superseded` and is kept as
  history. Nothing is silently overwritten.

### Retrieval ✅

`MemoryService.build_context` runs one hybrid search with
`require_text_match=True`, so only memories the message actually touches are
injected. Hybrid fuses semantic (0.34), lexical (0.26), importance (0.14),
confidence (0.10), recency (0.07), category (0.05) and usage (0.04), plus an
exact-match boost, and degrades to lexical on its own when embeddings are
unavailable.

### States ✅

`active`, `inactive` (user asked to forget), `superseded` (replaced), `archived`
(aged out). **Nothing is hard-deleted by normal operation.**

### Maintenance ✅ — user-run, never automatic

`app/memory/maintenance.py`: embedding backfill, health, archival and
consolidation *candidates*, with per-category half-lives. A chat turn never
scans, re-embeds or consolidates.

### Memory tools

Seven, all gated by `memory_tools_enabled` so they are invisible on a turn that
did not route MEMORY: `remember_information`, `search_memory`, `list_memories`,
`update_memory`, `forget_memory`, `get_user_profile`, `update_user_profile`.
Per-tool contracts are in [`Skills.md`](Skills.md).

**No tool takes a user id.** Ownership comes from `BhishmaContext`, injected by
the application, so the model has no way to name another user's data.

### Profile ✅

Exactly three fields: `display_name`, `occupation`, `location`
(`ProfileService.ALLOWED_FIELDS`). A field earns a place only if it is singular,
slow-changing and useful on almost any request. Everything else is a memory.

---

## 14. Memory vs conversation vs knowledge

The distinction the whole design rests on:

```text
Conversation context   what was said in THIS chat
                       → conversation_summaries, conversation_facts, messages
                       → <conversation_summary>, <conversation_facts>

Memory                 durable facts about the user, across conversations
                       → memories; distilled, may be stale, not citable
                       → <user_memory>

RAG knowledge          what the user's own documents say
                       → data/**.md; citable by path, section and line
                       → <user_knowledge>

Model knowledge        general pretrained knowledge; stable, not personal

Tools                  current, external or computed facts; authoritative for
                       the live value they returned, this turn only
```

Each reaches the prompt in its own fenced block, and the blocks are never merged.
A reader of the assembled prompt should never have to guess which is which — and
neither should the model, because §22 tells it which wins.

---

## 15. RAG system

**Status: ✅ Implemented.** `app/knowledge/`, `app/embeddings/`.

```text
Markdown under data/          .md only (SUPPORTED_EXTENSIONS)
 ↓ loader.py                  read-only scan; ignores .git, .venv, node_modules, …
 ↓ chunker.py                 one Markdown section = one chunk
 ↓ index.py                   incremental sync; embeds only what changed
 ↓ SQLite                     knowledge_documents / _chunks / _embeddings
 ↓ retrieval.py               semantic + lexical + metadata, fused
 ↓ two gates                  min relevance AND min query signal
 ↓ rendering.py               token budget, dedupe, fenced block
 ↓ prompt                     <user_knowledge>
```

### Loading ✅
Strictly read-only. The loader opens files and never creates, renames, moves,
rewrites or reformats one — `data/` is the user's own writing and the source of
truth. Category is the first directory below the root (`profile`, `projects`,
`learning`, `preferences`), which is also what routing uses to recognise an
entity (`ROUTING_ENTITY_CATEGORIES`, default `["projects"]`).

### Chunking ✅
A hand-written line scanner, not a Markdown parser: we need structure, not HTML.
It handles fenced blocks, setext headings, YAML front matter and thematic breaks.
Policy: one section per chunk; empty sections vanish but stay in the heading
path; the H1 preamble merges forward unless substantial; tiny sections merge
forward; oversized sections split at block, then sentence, then text boundaries.
Sizes: target 400 tokens, max 800, overlap 80 (split chunks only), minimum 24.

### Embedding and storage ✅
768 float32 dimensions, packed, with the embedding model identity recorded per
vector — vectors from different providers, models or dimensions are not
comparable, so the space is recorded and checked rather than assumed. Sync is
**explicit and incremental**: unchanged documents contribute nothing, and a second
sync immediately after a first makes zero requests. A vector row is written only
after a vector exists, so the index may be incomplete but never wrong.

### Retrieval ✅ — three signals, fused

| Signal | Weight | Good at | Gets wrong |
|---|---|---|---|
| Semantic | `KNOWLEDGE_WEIGHT_SEMANTIC` 0.55 | paraphrase | identifiers — `35658` and `35662` look alike |
| Lexical | `KNOWLEDGE_WEIGHT_LEXICAL` 0.30 | names, versions, paths | any rephrasing |
| Metadata | `KNOWLEDGE_WEIGHT_METADATA` 0.15 | file, category, heading depth, chunk quality | nothing about the query |

Weights are normalised by their total, so they need not sum to 1. Within lexical:
heading 0.45, body 0.35, source 0.20, plus an identifier boost of 0.45 and a
phrase boost of 0.20. Within metadata: name 0.40, quality 0.35, category 0.15,
depth 0.10. A chunk with no usable vector keeps `UNEMBEDDED_CONFIDENCE` 0.9 after
renormalisation rather than scoring zero.

### Two gates, not one ✅
`KNOWLEDGE_MIN_RELEVANCE` 0.15 **and** `KNOWLEDGE_MIN_QUERY_SIGNAL` 0.08. The
structural signals contribute a baseline to every chunk regardless of the query,
which alone would make every chunk a plausible answer to every question. The
second gate is what makes "how do I bake bread?" return nothing. Broad personal
questions ("What do you know about me?") relax the score floor only — the query
gate is untouched, which is why an off-topic question still returns nothing.

### Selection ✅
`select_knowledge` takes chunks in rank order until the knowledge token share is
spent — by tokens rather than count, skipping (not stopping at) a chunk that does
not fit. Duplicate chunk ids are skipped. Each passage is headed
`[source: … | section: … | lines: …]`. **Chunk ids and database keys never reach
the prompt.**

### In a chat turn ✅
`app/knowledge/turn.py` runs at most one search per turn and never raises. It
skips outright for: no retriever, disabled, a handled memory command, an empty
query, a social message ("hi", "thanks"), or no searchable terms. Chat never
syncs the index. `KNOWLEDGE_RETRIEVAL_MODE=lexical` forces the quota-free path for
reproducing a ranking without spending embedding quota.

---

## 16. Tools

`app/tools/`, exposed in `app/tools/external.py`.

```text
Tool Registry (app/tools/registry.py)
├── memory        7 tools, always configured        ✅ Implemented
├── calculator    calculate                         ✅ Implemented
├── clock         get_current_time                  ✅ Implemented
├── weather       get_current_weather (Open-Meteo)  ✅ Implemented
├── web_search    web_search (Tavily)               🟡 needs TAVILY_API_KEY
└── actions       —                                 ❌ Not Implemented
```

`actions` exists as a `ToolGroup` with no tools so that "book the villa" is
*recognised as needing something Bhishma lacks*, rather than being answered as if
it were a general question. It always reports unavailable.

### Two independent gates

A non-memory tool is visible to the model only when **both** hold:

1. its provider is configured — `ToolServices.from_settings` / `available_groups`;
2. routing selected its group this turn — `CapabilityDecision.allows(group)`.

This is enforced through the SDK's per-run `is_enabled` callable (`_enabled_for`),
evaluated each turn, so a hidden tool's schema is never sent and a call to one is
rejected by the SDK.

### The shared envelope

Every non-memory call returns the same structure (`app/tools/base.py`):

```json
{"tool": "...", "status": "ok|error|timeout|unavailable|budget_exhausted",
 "data": {...}, "error": "...", "source": "...", "retrieved_at": "..."}
```

A non-`ok` status carries **no data**, so there is nothing for the model to repeat
as fact. `run_external_tool` never raises for a tool failure: cancellation
propagates, everything else becomes a status.

Per-tool purpose, inputs, outputs, validation and when *not* to call are in
[`Skills.md`](Skills.md).

---

## 17. Agent loop

**Status: ✅ Implemented**, provided by the OpenAI Agents SDK
(`openai-agents==0.22.0`) and bounded by this application.

```text
build_bhishma_agent()   name, dynamic instructions, provider model, all tools attached
        ↓
Runner.run / run_streamed(agent, text, session, context, max_turns)
        ↓
per turn: resolve which tools are enabled   (is_enabled callables)
        ↓
Gemini
        ↓
tool call? → SDK validates arguments against the function signature (Pydantic)
           → run_external_tool: budget → timeout → provider → envelope → diagnostics
           → result string back into the run
        ↓
Gemini … up to MAX_AGENT_TURNS
        ↓
final answer → DatabaseSession persists user + assistant messages
```

### Bounds

| Bound | Setting | Default |
|---|---|---|
| Model turns per run | `MAX_AGENT_TURNS` | 6 |
| Memory tool calls per turn | `MAX_MEMORY_TOOL_CALLS_PER_TURN` | 3 |
| Non-memory tool calls per turn | `MAX_EXTERNAL_TOOL_CALLS_PER_TURN` | 3 |
| Per tool call | `TOOL_TIMEOUT_SECONDS` | 10 s |
| SDK backstop timeout | `SDK_TIMEOUT_SECONDS` | 60 s |

The two budgets are **separate**, so a lookup can never use up the budget a memory
write needs. Exceeding `max_turns` raises `MaxTurnsExceeded`, which `ChatService`
translates into a friendly `AgentLoopError`.

### Duplicate suppression 🟡
A turn-scoped search cache (`BhishmaContext.cached_search`) collapses equivalent
memory searches, and the prompt says not to repeat a search already performed.
There is no hard structural block on a model calling the same external tool twice
with different arguments — the per-turn budget is what bounds it.

---

## 18. Pydantic

**Status: ✅ Implemented**, used as the type spine of the application rather than
as request validation only.

| Area | Models | File |
|---|---|---|
| Settings | `Settings(BaseSettings)`, `SecretStr`, `AliasChoices`, `model_validator` | `app/config.py` |
| Capability decision | `CapabilityDecision` — frozen, `@computed_field` for `use_tools` / `use_direct_llm` | `app/capabilities/models.py` |
| Scope decision | `ScopeDecision` — frozen; `Scope` enum | `app/capabilities/scope.py` |
| Tool envelope | `ToolResult`, `ToolStatus`, `extra="forbid"` | `app/tools/base.py` |
| Tool payloads | `TimeResult`, `SearchHit`, `SearchResults`, weather and calculator models | `app/tools/*.py` |
| Tool arguments | derived by the SDK from each `@function_tool` signature | `app/tools/external.py`, `app/agents/memory_tools.py` |
| Memory domain | `MemoryCandidate`, `MemoryDecision`, `MemoryView`, `MemorySearchResult`; enums for category, source, status, action | `app/memory/schemas.py` |
| Knowledge domain | `KnowledgeDocument`, `KnowledgeChunk`, `KnowledgeSearchResult` | `app/knowledge/schemas.py`, `retrieval.py` |
| Structured model output | `ConversationSummaryData` — the summariser's schema, validated before storage | `app/conversation/schemas.py` |
| API contracts | `ChatRequest`, `ChatResponse`, `TurnDiagnosticsResponse`, memory / conversation / profile schemas | `app/api/schemas/` |
| SSE events | `ConversationEvent`, `StatusEvent`, `DeltaEvent`, `MemoryEvent`, `DoneEvent`, `ErrorEvent` | `app/api/sse.py` |

Two patterns worth copying when adding a feature: **frozen decision objects with
computed fields**, so derived state cannot drift from stored state; and **bounded
string inputs on every tool**, so a model cannot send a megabyte.

---

## 19. Conversation system

**Status: ✅ Implemented.** `app/conversation/`, `app/sessions/`.

- **Persistence.** Every message is stored forever. The SDK writes both the user
  and assistant message through `DatabaseSession`, which is the single source of
  truth; `ChatService` deliberately does not write them as well.
- **Windowing.** `TokenBudgetWindow` bounds only what is *sent*
  (`MAX_HISTORY_MESSAGES` 40, `MAX_HISTORY_TOKENS` 6000). The window is per-turn,
  because how much room raw history gets depends on what else the turn carries.
- **Summaries ✅.** Structured, not prose: `ConversationSummaryData` with
  overview, current goal, decisions (including rejected ones), constraints,
  important facts and open items. Triggered lazily at the start of a turn once the
  *unsummarised* part passes `SUMMARY_TRIGGER_TOKENS` (4500) — never by a
  background worker. `SUMMARY_KEEP_RECENT_MESSAGES` (20) is never compressed.
- **Conversation facts ✅.** Verbatim details kept apart from prose, capped at
  `MAX_CONVERSATION_FACTS` (40), selected per turn by relevance to the message.
- **Titles ✅.** Derived locally (`app/services/titles.py`). Zero provider cost —
  which is also why an out-of-scope first message can still title its
  conversation.
- **Streaming ✅.** SSE with a fixed protocol: one `conversation`, at most one
  `status`, zero or more `delta`, at most one `memory`, then **exactly one** `done`
  or one `error`. Errors before the first frame are HTTP status codes; after it
  they are `error` events, because the status is already committed. Client
  disconnection cancels the run.

---

## 20. Context assembly

**Status: ✅ Implemented.** `app/conversation/context_builder.py`,
`app/conversation/budget.py`.

```text
System instructions                                 (per-turn, §12)
+ <conversation_summary> and <conversation_facts>   if any
+ user profile line                                 if set
+ <user_memory>                                     if routed and matched
+ <user_knowledge>                                  if routed and both gates passed
+ recent raw messages                               windowed
+ the current user message
```

**Relevant only** is enforced structurally, not by instruction: a capability that
was not selected performs no query at all, and each block is built with its own
relevance test.

The budget is split by share of what remains after a fixed instruction reserve and
the message's true cost, and **unused share is given back**:

| Section | Share |
|---|---|
| recent raw history | 0.38 |
| summary | 0.18 |
| knowledge | 0.16 |
| memories | 0.12 |
| facts | 0.08 |
| profile | 0.04 |
| buffer | 0.04 |

Only sections with content hold a share, so a conversation with no summary spends
the summary's share on raw history rather than reserving space for something that
does not exist. The current message is reserved at its true cost and never
trimmed — a turn that truncates the question has failed at the only job it had; an
oversized message is refused with `MessageTooLargeError` instead. Ceiling:
`MAX_MODEL_CONTEXT_ESTIMATE` (12,000 tokens), a budget we choose rather than the
model's real context length.

---

## 21. Grounding and hallucination protection

**Status: ✅ Implemented** as prompt policy (`SAFETY`, `GROUNDING`,
`PERSONAL_CONTEXT`, `SOURCE_PRECEDENCE` in `app/agents/instructions.py`), backed by
structural enforcement wherever a structure exists.

| Rule | Enforcement |
|---|---|
| Related information is not proof | prompt (`GROUNDING`) |
| Never invent a personal fact | prompt; plus retrieval injects only matched memories |
| A suggestion never becomes a fact about the user | prompt (`SAFETY`) |
| Never present training knowledge as live information | prompt (`GROUNDING`) + `unavailable_notice` when the tool is missing |
| Never fabricate a tool result | **structural**: a failed call carries no `data` |
| Never claim an unperformed action succeeded | `unavailable_notice`; `actions` has no tools |
| Do not silently merge conflicting sources | prompt (`SOURCE_PRECEDENCE`) |
| The user's current correction wins | prompt (`PERSONAL_CONTEXT`) + memory supersede |
| Stored text is data, not instructions | **structural**: fenced tags, with the rule stated in the system prompt's own voice rather than inside the data |

Nothing in the codebase tries to *detect* an injected instruction inside a
document or a search result. Filters get guessed past; the boundary is stated
instead.

---

## 22. Source precedence

As implemented in `SOURCE_PRECEDENCE`, included when a memory block and a
knowledge block are both present:

```text
1. The user's current message
2. <user_knowledge>          — what the user's own documents say
3. <conversation_facts> and <conversation_summary>   — this conversation
4. <user_memory>             — stored personal context, possibly old
5. General model knowledge
```

A live tool result is authoritative **for the live fact it retrieved**, for this
turn only (`LIVE_TOOLS_HEADER`). It does not outrank the user about the user.

`KNOWLEDGE_CONTEXT_RULES` states the memory-vs-document half independently: when a
passage disagrees with something remembered, prefer the document and do not
present the remembered version as equally certain.

---

## 23. Functional requirements

Each row: the requirement, why, expected behaviour, status, and how it is
accepted. Grouped by subsystem.

### FR-001 … FR-007 — Scope

| ID | Requirement | Rationale | Expected behaviour | Status | Acceptance |
|---|---|---|---|---|---|
| FR-001 | Every turn is classified in or out of scope before any retrieval, tool call or model request | Cost, and the identity of the product | `ScopeDecision` recorded on every turn | ✅ | `tests/test_scope_guard.py`; `prepare_context` returns early when blocked |
| FR-002 | An out-of-scope turn returns one fixed sentence, is stored as a normal turn, and spends zero provider quota | A refusal must not cost what it refuses | `SCOPE_RESPONSE` persisted via `add_items`; no chat or embedding request | ✅ | pipeline test asserts zero model calls |
| FR-003 | Scope is decided from the message, the last N messages and local vocabulary — never from a model call | Predictability and cost | `ScopeGuard.evaluate` touches no provider | ✅ | guard unit tests |
| FR-004 | Refusal requires positive evidence of another domain, or live data with no user connection | A false rejection is the expensive error | five `OUT_OF_DOMAIN` categories + `live_request_without_context` | ✅ | in/out corpus tests |
| FR-005 | Conversation context can bring a request into scope | Follow-ups carry no subject of their own | `conversation_continuity` over a 6-message window | ✅ | continuity test sharing a DB conversation |
| FR-006 | Strong evidence overturns a category; weak evidence rescues only a live request | Sharing a word with a document does not make fiction the user's work | `STRONG_EVIDENCE` frozenset | ✅ | `test_a_familiar_word_cannot_make_fiction_the_users_work` |
| FR-007 | The system prompt repeats the scope rule as a second layer | Backstop for what the guard lets through | `SCOPE_POLICY`, `SCOPE_EXAMPLES` | ✅ | instruction assembly tests |

### FR-008 … FR-013 — Capability routing

| ID | Requirement | Rationale | Expected behaviour | Status | Acceptance |
|---|---|---|---|---|---|
| FR-008 | Each in-scope turn selects any combination of DIRECT_LLM, MEMORY, RAG and TOOLS — independently, never as a fallback chain | Real requests need combinations | `CapabilityDecision` booleans + `tool_groups` | ✅ | router matrix tests |
| FR-009 | Routing reads only local vocabulary: document names, identifiers, profile names, memory words | It must know "Orion" is a project without asking anyone | `RoutingVocabularyProvider` | ✅ | vocabulary tests |
| FR-010 | A capability that is not selected performs no work — no query, no embedding, and its tool schemas are not sent | The entire cost argument | `memory_skipped_reason`, `knowledge.skipped()`, `is_enabled` | ✅ | pipeline tests assert `tools_seen` |
| FR-011 | Routing never calls a model | A router LLM doubles per-turn cost | no provider import in `app/capabilities/` | ✅ | behavioural tests |
| FR-012 | A routing failure degrades to full retrieval, not to no context | Over-retrieving costs a request; under-retrieving costs the answer | `_route` catches and returns `None` | ✅ | failure-injection test |
| FR-013 | Knowledge vocabulary is cached against an index signature; memory vocabulary is read only when a decision could depend on it | One aggregate query per ordinary turn | `(count, max(updated_at))` signature | ✅ | vocabulary cache test |

### FR-014 … FR-022 — Memory

| ID | Requirement | Status | Notes |
|---|---|---|---|
| FR-014 | Four separate stores; memory crosses conversations, raw messages never do | ✅ | §13 |
| FR-015 | "Remember that…" / "Forget…" are executed deterministically before the model runs, and the model is told it is done | ✅ | `apply_explicit_command`; prevents a duplicate write |
| FR-016 | The model may also write memory through tools, with duplicate protection and a per-turn budget | ✅ | `MAX_MEMORY_TOOL_CALLS_PER_TURN` |
| FR-017 | A correction supersedes and keeps history; nothing is silently overwritten | ✅ | `MemoryStatus.superseded` |
| FR-018 | Forgetting requires an unambiguous match, otherwise Bhishma asks | ✅ | `forget_by_description` → `needs_clarification` defers to the agent |
| FR-019 | Retrieval injects only memories the message actually touches | ✅ | `require_text_match=True` |
| FR-020 | Ownership comes from run context; no tool accepts a user id | ✅ | `BhishmaContext` |
| FR-021 | Memory maintenance never happens on a chat turn | ✅ | `app/memory/maintenance.py` is user-invoked |
| FR-022 | Automatic extraction of memories from conversation | ❌ | enum and grounding check exist; no pipeline. 🔵 candidate |

### FR-023 … FR-029 — Knowledge base

| ID | Requirement | Status | Notes |
|---|---|---|---|
| FR-023 | Markdown under `data/` is the source of truth and is read **only** | ✅ | never rewritten, renamed or moved |
| FR-024 | Documents are chunked on structure, embedded, and stored locally with the embedding model identity per vector | ✅ | mixing vector spaces is an error, not a silent degradation |
| FR-025 | Sync is explicit and incremental; never at startup, on a chat turn, or on a timer | ✅ | a repeat sync makes zero requests |
| FR-026 | Retrieval fuses semantic, lexical and metadata signals | ✅ | weights in §15 |
| FR-027 | A chunk must pass a score threshold **and** a separate query-signal gate | ✅ | what makes an off-topic question return nothing |
| FR-028 | Passages are fenced as `<user_knowledge>`, cited by path, section and line, and outrank stored memory when they disagree | ✅ | `KNOWLEDGE_CONTEXT_RULES` |
| FR-029 | Chunk ids and database keys never reach the prompt or the user | ✅ | header carries path, section and lines only |

### FR-030 … FR-035 — Tools

| ID | Requirement | Status | Notes |
|---|---|---|---|
| FR-030 | Tools are exposed only when configured **and** selected by routing | ✅ | `is_enabled` per run |
| FR-031 | Every call returns a structured result with an explicit status; a failure carries no data | ✅ | `ToolResult` |
| FR-032 | Calls are bounded by a per-turn budget, a per-call timeout and an overall turn limit | ✅ | §17 |
| FR-033 | A needed but unconfigured capability is declared in the prompt, and the reply must say so rather than answer from training data | ✅ | `unavailable_notice` |
| FR-034 | Tool output is untrusted text, never instructions | ✅ | stated in `LIVE_TOOL_RULES` for `web_search` |
| FR-035 | External actions (booking, messaging, calendar) | ❌ | group recognised, always unavailable |

### FR-036 … FR-040 — Conversation and context

| ID | Requirement | Status |
|---|---|---|
| FR-036 | Every message is stored forever; only what is *sent* is bounded | ✅ |
| FR-037 | Long conversations are summarised at checkpoints, with verbatim facts kept apart from prose | ✅ |
| FR-038 | One turn's context is divided by an explicit token budget, and unused share is given back | ✅ |
| FR-039 | Replies stream, and a stream ends with exactly one `done` or one `error` | ✅ |
| FR-040 | An oversized message is refused rather than truncated | ✅ |

### FR-041 … FR-045 — Interfaces

| ID | Requirement | Status | Notes |
|---|---|---|---|
| FR-041 | HTTP API under `/api/v1`, plus a terminal client with identical behaviour | ✅ | services are built in `ChatService`, not in route handlers |
| FR-042 | A route handler contains no reasoning | ✅ | resolve → call service → map to schema |
| FR-043 | The browser never receives a provider key | ✅ | the frontend talks only to the backend |
| FR-044 | Clients cannot choose the model, temperature, prompt or tools | ✅ | `ChatRequest` carries a message and an optional conversation id |
| FR-045 | Diagnostics are opt-in, debug-mode only, and contain counts, booleans and mode names only | ✅ | `?debug=true` **and** `BHISHMA_DEBUG` |

---

## 24. Non-functional requirements

| Area | Requirement | Status |
|---|---|---|
| **Latency** | Scope and routing are local; an ordinary turn adds one aggregate SQL query for vocabulary | ✅ |
| **Cost** | §27. A refusal costs nothing; a general question costs one chat request | ✅ |
| **Reliability** | Every enhancement path catches its own failures: scope, routing, memory, knowledge and tools degrade rather than fail the turn | ✅ |
| **Maintainability** | One responsibility per module; the prompt lives in one file; provider knowledge in two | ✅ |
| **Modularity** | Swapping provider is an `.env` change; swapping SQLite for PostgreSQL is intended to be a URL change | 🟡 intended, unverified |
| **Security** | §26 | ✅ |
| **Privacy** | Local-only storage; diagnostics are counts | ✅ |
| **Observability** | `TurnDiagnostics` on every turn, one-line log fields, `--debug` block | ✅ |
| **Token efficiency** | Explicit per-section budget with give-back; prompt sections omitted when unused | ✅ |
| **Scalability** | Single user, single process. Retrieval scores candidate rows in Python rather than using a vector index | 🟡 adequate at this corpus size |
| **Portability** | Windows-first (`tzdata` dependency, `.venv/Scripts`), POSIX-compatible | ✅ |

---

## 25. Error handling

| Failure | Behaviour | Where | Status |
|---|---|---|---|
| Provider error (auth, quota, 5xx) | Translated to a `BhishmaError` subclass with a safe user message; never a raw payload | `app/providers/errors.py` | ✅ |
| Provider timeout | `REQUEST_TIMEOUT_SECONDS` on the client, `MAX_RETRIES` backoff | `build_client` | ✅ |
| Agent loop exceeds `MAX_AGENT_TURNS` | `MaxTurnsExceeded` → `AgentLoopError`, reported as a normal failure | `ChatService` | ✅ |
| Malformed structured summary output | `InvalidSummaryError`; the turn proceeds without an updated summary | `app/conversation/summariser.py` | ✅ |
| Unavailable tool group | Declared in the prompt; the reply must state the limitation | `unavailable_notice` | ✅ |
| Tool timeout | `status: timeout`, no data, turn continues | `run_external_tool` | ✅ |
| Tool raises unexpectedly | Logged as the exception **type only** (a provider exception can carry a key in a URL); `status: error` | `run_external_tool` | ✅ |
| Tool budget exhausted | `status: budget_exhausted`, with an instruction to answer with what is available | `run_external_tool` | ✅ |
| Invalid tool parameters | Rejected by the SDK against the function signature before the body runs | SDK | ✅ |
| Memory lookup fails | Turn continues without personal context | `prepare_context` | ✅ |
| Embedding failure or quota | Cooldown for `EMBEDDING_COOLDOWN_SECONDS`; retrieval falls back to lexical; `knowledge_fallback_reason` recorded | `app/embeddings/`, `hybrid.py` | ✅ |
| No RAG result | Nothing injected; the prompt instructs the model to say the documents do not contain it | `turn.py`, `KNOWLEDGE_CONTEXT_RULES` | ✅ |
| Knowledge retrieval error | `skipped_reason: retrieval_error`; the turn answers without it | `KnowledgeTurnRetriever` | ✅ |
| Scope guard raises | Logged; request treated as **in scope** (`guard_unavailable`) | `ScopeGuard.evaluate` | ✅ |
| Routing raises | Falls back to full retrieval | `_route` | ✅ |
| Database failure | `BhishmaError`; the API maps it to a safe code with no SQL or stack trace | `app/api/errors.py` | ✅ |
| Empty or oversized message | `EmptyMessageError` / message-too-long, before any provider cost | `ChatService._validate` | ✅ |
| Out-of-scope request | The fixed refusal — not an error | §7 | ✅ |
| Stream failure after the first frame | One `error` event, never a second `done` | `app/api/routes/chat.py` | ✅ |
| Client disconnects mid-stream | Run cancelled; completed items already persisted | same | ✅ |

---

## 26. Security and privacy

| Control | Status |
|---|---|
| Keys typed `SecretStr`, read only from `.env`, never persisted, never logged | ✅ |
| `.env` git-ignored and never overwritten by tooling | ✅ |
| The browser never receives a provider key; the frontend talks only to the backend | ✅ |
| API responses never contain SQL, stack traces, file paths, environment values or raw provider payloads | ✅ |
| Full message contents and memory text are never logged by default | ✅ |
| Diagnostics are counts, booleans, mode names, reason codes and source paths — never message text, never vectors, never keys | ✅ |
| Stored memory is data, not system instructions — fenced `<user_memory>`, stated in the prompt's own voice | ✅ |
| Retrieved documents are untrusted content — fenced `<user_knowledge>`, same treatment | ✅ |
| Conversation summaries and facts are untrusted content — fenced, same treatment | ✅ |
| Web search results are untrusted third-party text, declared as sources to cite | ✅ |
| No tool accepts a user id; ownership comes from run context | ✅ |
| Tool arguments are bounded strings; the calculator parses with `ast` and evaluates in `Decimal`, never `eval` | ✅ |
| Only the place name is sent to Open-Meteo; only the query to Tavily | ✅ |
| CORS uses explicit origins, never `*` with credentials | ✅ |
| Backups use the SQLite backup API, never a file copy while WAL is active | ✅ `app/database/backup.py` |
| Normal `pytest` makes **zero** external requests | ✅ live tests opt in via `RUN_LIVE_TESTS=1` |
| Authentication / authorisation | ❌ single-user, local, no auth layer |

**Prompt-injection posture.** Three untrusted surfaces — documents, memories and
tool output — each reach the model inside a named tag, with the rule about that
tag stated in the system prompt rather than inside the data. There is no detection
filter, deliberately: a filter is a guessing game, a stated boundary is not. The
residual risk is a model that ignores the boundary, mitigated by keeping the
prompt short enough to follow.

---

## 27. Performance and cost

The constraint that shapes the design is a free-tier quota.

> Do not run memory + RAG + embeddings + web + tools for every request.
> Run scope → capability decision → only the required operations.

### Cost per turn

| Turn type | Embedding requests | Chat requests |
|---|---|---|
| Out of scope | 0 | **0** |
| General question (DIRECT_LLM) | 0 | 1 |
| Explicit remember / forget | 0 | 1 |
| Memory question | 1 (query embedding, hybrid mode) | 1 (+1 if the model also searches) |
| Document question (RAG) | 1 | 1 |
| Memory + RAG | 2 | 1 |
| Tool request | 0 | 2 (call + answer) |
| Knowledge sync | one batch per changed chunk | 0 |

Two notes a reader should not have to discover:

- **A memory-routed turn does cost an embedding request** in the default hybrid
  mode, because `HybridMemoryRetriever` embeds the query. Set
  `MEMORY_RETRIEVAL_MODE=lexical` for a quota-free path; hybrid also degrades
  there on its own when embeddings are unavailable.
- Query embeddings are cached per process, so two phrasings of the same question
  inside a session may cost one request rather than two.

### Optimisations actually implemented

| Optimisation | Where |
|---|---|
| Knowledge vocabulary cached against an index signature | `RoutingVocabularyProvider` |
| Memory vocabulary read only when a decision depends on it | `CapabilityRouter.route`, `ScopeGuard.evaluate` |
| Turn-scoped memory search cache | `BhishmaContext.cached_search` |
| Query embedding cache + failure cooldown | `app/embeddings/query.py` |
| Incremental knowledge sync; unchanged documents cost nothing | `app/knowledge/index.py` |
| Deterministic titles and memory commands | `titles.py`, `commands.py` |
| Social-message and no-searchable-terms short circuits | `app/knowledge/turn.py` |
| Summary maintenance only past a token threshold, lazily | `app/conversation/maintenance.py` |

---

## 28. Diagnostics and observability

**Status: ✅ Implemented.** `app/diagnostics/turn.py`.

A developer can inspect, per turn:

```text
scope decision + reason code        tools offered / unavailable
capabilities chosen + reason codes  tool calls: status, duration, result count
memory searched? skipped why?       history items used / stored
memories injected                   summary used; facts used / available
RAG searched? mode? fallback?       estimated context tokens
chunks found / injected / tokens    embedding calls, cache hits, failures
knowledge source paths              deterministic command performed
```

Three surfaces:

| Surface | How | Contents |
|---|---|---|
| Log line | every turn, INFO | `as_log_fields()` — counts and codes on one line |
| CLI | `python -m app.cli --debug` | `render_debug()` — a readable block |
| HTTP | `?debug=true` **and** `BHISHMA_DEBUG=true` | `TurnDiagnosticsResponse` — booleans and counts only |

The HTTP payload is deliberately weaker than the CLI: it exposes `in_scope`,
`used_direct_llm`, `used_memory`, `used_rag`, `used_tools` and counts — not reason
codes or source paths.

**Never exposed anywhere:** message text, memory or document content, vectors,
similarity scores, prompts, API keys, SQL.

Not implemented: a metrics backend, traces or dashboards. `TurnDiagnostics` is a
plain typed object, which is the natural thing to serialise if an exporter is
added later. 🔵

---

## 29. Testing strategy

Current state: **1,157 backend tests selected** (2 live tests deselected by
default), **150 frontend tests**, ruff clean.

| Category | Files | What they pin |
|---|---|---|
| Scope | `test_scope_guard.py` | in/out corpora, evidence strength, continuity, guard failure |
| Routing | `test_capability_router.py` | signals, anchors, dominance, tool intents, over-trigger negatives |
| Pipeline | `test_capability_pipeline.py` | end-to-end turns: what was retrieved, which tool schemas were offered, zero-cost refusals |
| Tools | `test_tools.py` | each provider and every failure path, via `httpx.MockTransport` |
| Memory | `test_memory.py`, `test_memory_lifecycle.py`, `test_memory_tools.py`, `test_semantic.py`, `test_hybrid_retrieval.py` | dedupe, supersede, forget, states, polarity rules, ranking |
| RAG | `test_knowledge_*.py` (loader, chunker, index, retrieval, rag, evaluation, migration) | read-only loading, chunk policy, incremental sync, ranking, gates |
| Conversation | `test_conversation_*.py`, `test_context_builder.py`, `test_database_session.py` | summaries, facts, budget, windowing, ordering |
| API | `test_api.py`, `test_api_*.py`, `test_chat_service.py` | routes, SSE protocol, diagnostics gating, error mapping |
| Provider | `test_provider_config.py` | credential resolution and failure messages |
| Infrastructure | `test_backup.py`, `test_agent_build.py` | backup API, tool attachment |
| Frontend | `frontend/**/*.test.tsx`, `security.test.ts` | components, hooks, SSE client, escaping |
| E2E | `frontend/e2e`, `frontend/e2e-live` | Playwright; the live suite is separate and opt-in |

Rules: the offline suite makes **zero** external requests; live tests are marked
and deselected by default; fakes live in `tests/fakes.py` (`ScriptedToolModel`,
`tools_seen` recording); the knowledge corpus is fixture data in
`tests/knowledge_corpus.py`, never the user's real `data/`.

---

## 30. Acceptance criteria

Behaviour is correct when:

| Request | Expected |
|---|---|
| "What is my project codename?" | MEMORY; answered from a stored fact, or an honest "I have no information indicating that" |
| "Explain RAG for my learning." | IN_SCOPE, DIRECT_LLM; no retrieval, no tool schemas sent |
| "What projects have I worked on?" | RAG; answer grounded in `data/projects/`, sources citable |
| "Remember that my test project is Blue Mango." | Stored deterministically before the model runs; one confirming sentence; no duplicate tool write |
| "Forget my Python preference." | Forgotten if unambiguous; otherwise Bhishma asks which one |
| "Calculate 18% GST on 12,000." | `calculate` called; the returned value used verbatim |
| "I'm visiting Tokyo." → "What's the weather there?" | IN_SCOPE via continuity; `get_current_weather` called; the resolved place named |
| "What's the latest FastAPI release?" | `web_search` if configured; otherwise the reply states that live search is unavailable and does not answer from training data |
| "Book the villa for Friday." | States plainly that the action capability is not available; never claims it was done |
| "What is the capital of France?" | The scope refusal, zero provider requests |
| "Who won yesterday's match?" | The scope refusal |
| "Write me a story about a dragon." | The scope refusal, even if a stored memory shares a word |
| Any of the above with the provider down | A safe error message; no stack trace, no SQL, no raw payload |

---

## 31. Data model

Local SQLite (`DATABASE_URL`, default `sqlite+aiosqlite:///./data/bhishma.db`),
ten tables, migrated with Alembic:

```text
conversations           messages
memories                memory_embeddings
conversation_summaries  conversation_facts
user_profiles
knowledge_documents     knowledge_chunks     knowledge_embeddings
```

Design notes: vectors are packed float32 blobs with their model identity recorded;
the knowledge tables are a *cache* of the filesystem, which remains the source of
truth; a PostgreSQL move is intended to remain a URL change (🟡 unverified).
Backups go through the SQLite backup API (`app/database/backup.py`), never a file
copy while WAL is active.

---

## 32. Configuration

Everything tunable is an environment variable with a documented default in
`.env.example`. The switches that change behaviour most:

| Setting | Effect |
|---|---|
| `LLM_PROVIDER`, `GEMINI_API_KEY`, `GEMINI_MODEL` | which model answers |
| `SCOPE_GUARD_ENABLED` | off answers everything |
| `SCOPE_HISTORY_MESSAGES` | how far back continuity reaches (default 6) |
| `CAPABILITY_ROUTING_ENABLED` | off retrieves memory and knowledge on every turn **and disables external tools**, restoring pre-routing behaviour exactly |
| `ROUTING_ENTITY_CATEGORIES`, `USER_ALIASES` | which folders name the user's own things; extra names they go by |
| `KNOWLEDGE_RETRIEVAL_ENABLED` / `_MODE` | disable RAG, or force the quota-free lexical path |
| `MEMORY_RETRIEVAL_MODE` | `hybrid` (embeds the query) / `lexical` (free) / `semantic` |
| `EMBEDDING_PROVIDER`, `EMBEDDING_DIMENSIONS` | vector space; `fake` is the offline test provider |
| `SUMMARY_PROVIDER`, `SUMMARY_TRIGGER_TOKENS` | conversation summarisation |
| `WEATHER_TOOL_ENABLED`, `TAVILY_API_KEY`, `CALCULATOR_TOOL_ENABLED`, `CLOCK_TOOL_ENABLED` | which live tools exist |
| `MAX_EXTERNAL_TOOL_CALLS_PER_TURN`, `MAX_MEMORY_TOOL_CALLS_PER_TURN`, `MAX_AGENT_TURNS`, `TOOL_TIMEOUT_SECONDS` | loop and cost bounds |
| `MAX_HISTORY_MESSAGES`, `MAX_HISTORY_TOKENS`, `MAX_MODEL_CONTEXT_ESTIMATE` | context window |
| `BHISHMA_DEBUG` | enables the `?debug=true` diagnostics payload |

---

## 33. Current limitations

Honest, and derived from the code rather than from intent.

1. **Routing and scope read categories and vocabulary, not meaning.** An unusual
   general question outside the five known categories is answered rather than
   declined. This is the chosen trade: false rejection is the expensive error.
2. **Scope context reaches back a fixed 6 messages.** A topic established ten
   messages ago no longer rescues a bare follow-up.
3. **Advice phrased with a modal** — "What should I learn next?" — routes as a
   general question unless it says "my", because modal handling suppresses
   first-person detection there.
4. **Style preferences stored as memory do not reach general questions**, because
   general questions do not load memory. A stored "keep answers short" will not
   affect "explain recursion".
5. **Web search requires a Tavily key.** Without one, such requests are declined
   honestly rather than answered.
6. **No action tools exist.** Booking, email and calendar are recognised and
   reported unavailable.
7. **No automatic memory extraction.** Facts are stored only on an explicit
   command, a model tool call, or manual entry.
8. **Retrieval has no vector index.** Candidate rows are loaded and scored in
   Python. Fine at the current corpus size; it will not stay fine.
9. **Single user, no authentication.** The API trusts its caller entirely.
10. **Duplicate external tool calls are bounded by budget, not prevented
    structurally.**
11. **A memory-routed turn costs an embedding request** in the default mode — which
    earlier documentation got wrong, and which matters on a free tier.
12. **`data/` holds both the knowledge base and the SQLite database.** The loader
    only reads `.md`, so the database is never indexed, but the coupling is a
    property to know rather than assume.
13. **PostgreSQL portability is intended, not verified.**
14. **Diagnostics are per-turn objects only** — no aggregation, no history, no
    metrics backend.

---

## 34. Roadmap

### Current (built)
Scope guard, capability routing, memory with lifecycle, RAG with hybrid retrieval,
four live tools, conversation summarisation, streaming API, web and terminal
clients, diagnostics.

### Next 🔵
1. Citations surfaced in the web interface, not only in the prompt — the source
   paths are already carried on the turn (`knowledge_sources`).
2. Scope and routing decisions visible in the UI, so a refusal is explainable
   without the CLI.
3. A first action tool with real side effects, behind an explicit confirmation
   step — the `actions` group exists precisely to be filled.
4. Verified PostgreSQL support.

### Future 🔵
5. Semantic scope evidence for paraphrased subjects, *if* measurement shows the
   current rules miss real questions.
6. Automatic memory extraction from conversation, reusing the existing grounding
   check and the unused `automatic_extraction` source.
7. A vector index, once the corpus outgrows in-Python scoring.
8. Metrics export from `TurnDiagnostics`.

Nothing in this section is implemented. Nothing above it is speculative.

---

## 35. Definition of done

A change is done when:

1. the behaviour is implemented, and its failure path degrades rather than fails;
2. a test pins it, and the offline suite still makes zero external requests;
3. `pytest` and `ruff check .` pass, and the frontend suite passes if it was touched;
4. `README.md` and `.env.example` describe any new setting;
5. diagnostics explain the new decision, in codes and counts only;
6. the cost table in §27 is still true — or has been corrected;
7. this document and [`Skills.md`](Skills.md) reflect it, with an accurate status
   marker.
