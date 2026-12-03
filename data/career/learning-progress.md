# Career Learning Progress

## Baseline Recorded on 2026-09-30

This is a current-state baseline. It does not claim that all topics were
learned during September 2026.

### Previously Studied

- Python variables, data types, conditions, loops, and functions
- Python scope and recursion
- Lambda functions
- Object-oriented programming concepts
- Python virtual environments
- FastAPI and Pydantic concepts
- REST API and database concepts

### Current Applied Learning

- Building Bhishma with Python and FastAPI
- Async API and database code
- AI provider integration
- AI agents and tool calling
- Long-term memory
- RAG and hybrid retrieval
- Embeddings and context management
- Next.js frontend integration
- Backend and frontend testing

### Next Career-Focused Topics

1. Advanced Python and maintainable package design
2. FastAPI authentication and authorization
3. PostgreSQL indexing, transactions, and query optimization
4. Docker and reproducible deployment
5. Background jobs, queues, caching, and rate limiting
6. Logging, metrics, tracing, and production debugging
7. LLM evaluation and prompt regression testing
8. RAG evaluation and retrieval-quality measurement
9. Backend and AI system-design interviews

## Progress Entry Template

Add one entry each week:

```text
## YYYY-MM-DD

- Learned:
- Built:
- Debugged:
- Evidence produced:
- Difficulty encountered:
- Next action:
```

Only dated entries should be used to answer questions such as "What did I
learn during the last three months?"

---

# Recent Learning — The Last 3 Months

This section answers questions phrased as "what have I learned recently", "the
last 3 months", "the last three months", "this quarter", "recent learning
progress", or "my learning timeline".

The three months before October 2026 are **July 2026, August 2026 and
September 2026**. In order:

```text
July 2026       AI fundamentals, while still doing production website work
   ↓            tokens, embeddings, LLM APIs, agentic AI concepts
August 2026     Building a real AI system under cost constraints
   ↓            FastAPI, Pydantic, RAG, prompting, memory
September 2026  Security, payments and measurement
   ↓            audits, Stayflexi/Cashfree reconciliation, scope and routing
October 2026    Documentation, testing, and logging work properly
```

The through-line across these three months is a move from implementing features
to owning systems.

Full detail for each month is below.

---

# Reconstructed History

**These entries were not logged at the time.** They were reconstructed on
2 October 2026 from a master archive of past conversations, which is organised
by topic rather than by date. The months are reliable; the week-by-week ordering
inside each month is not.

When answering a time-windowed question, Bhishma may use these — but it should
say that the earlier months are reconstructed rather than logged, and it must
not invent a more precise date than the entry gives.

Anything from October 2026 onward should be logged properly using the weekly
template above and in `career/weekly-review.md`.

## 2026-07 — July 2026 — recent learning, three months ago

- **Learned:** AI fundamentals in earnest — tokens, incremental generation,
  vector embeddings, LLM API integration, agentic AI concepts. This is the month
  the AI track started in parallel with the website work.
- **Built:** Privy Stays property pages, content structure, CMS and admin work,
  search and booking surfaces. Early Bhishma work began.
- **Evidence produced:** Working property and content pages on the live site.
- **Next action taken:** Moved from AI concepts into actually building Bhishma.

## 2026-08 — August 2026 — recent learning, two months ago

- **Learned:** FastAPI and Pydantic applied rather than studied; RAG as a
  pipeline rather than a concept; embeddings and context management; prompting
  techniques — zero-shot, few-shot, persona, associative, ChatML, INST, and the
  practical finding that prompt length costs instruction-following on a small
  model.
- **Built:** Bhishma's backend through its early phases — conversations, memory,
  orchestration, routes, frontend integration.
- **Debugged:** Free-tier quota limits, which forced the move from a Flash model
  to `gemini-3.5-flash-lite`.
- **Evidence produced:** A running assistant with persistent conversations and
  long-term memory.
- **Difficulty encountered:** Keeping per-turn cost inside a free-tier key.

## 2026-09 — September 2026 — recent learning, last month

The densest month of the three, and the most senior work.

- **Learned:** Application security review as a discipline — auth bridges, JWT
  session handling, field-level access control, rate limiting, security headers,
  and dependency risk. Payment reconciliation across three systems. Marketing
  attribution modelling.
- **Built:**
  - Stayflexi and Cashfree booking integration, including the payment mapper
  - The `/corporate-offsites` page with its six curated properties and the
    six-step journey timeline
  - Bhishma's semantic memory, conversation summarisation, scope guard and
    capability routing
- **Debugged:** Bookings stuck at `Enquiry` with ₹0 after successful payment —
  traced to `recordExternalPayment` and the `STAYFLEXI_RECORD_PAYMENTS` flag,
  then to a payment mapper that only supported UPI.
- **Evidence produced:**
  - A security audit (20 September 2026) with five high-severity findings
  - An influencer marketing plan with an attribution model and a PowerPoint
  - A blog-title SEO audit across 52 titles
  - Measured performance: mobile LCP about 2.4 s, score about 96
- **Difficulty encountered:** Reconciling booking state across the website,
  Cashfree and Stayflexi when any one of them could be the source of truth.
- **Career impact:** This is the month the work stopped being "web development"
  and became production engineering — security, payments, measurement.

## 2026-10 — October 2026 — current month

- **Learned:** How to document a system for other engineers — product
  requirements, capability manuals, status honesty.
- **Built:** `Prd.md` and `Skills.md` for Bhishma; the structured knowledge base
  under `data/`.
- **Debugged:** An iPhone-only booking bug where the site still asked the user to
  sign in after they had. Root-cause analysis in progress.
- **Evidence produced:** 1,155 backend tests and 150 frontend tests passing.
- **Next action:** Start logging weekly from this point rather than
  reconstructing afterwards.

## What the Three Months Show

```text
July        AI concepts, alongside production website work
  ↓
August      Building a real AI system; cost constraints shaping design
  ↓
September   Security, payments, measurement — production engineering
  ↓
October     Documentation, testing, and the discipline of recording work
```

The through-line is a move from implementing features to owning systems. The
gap it also shows: none of this was logged as it happened, which is why the
first three months had to be reconstructed at all.
