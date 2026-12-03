# AI Engineering Learning

What Pavan has studied on the AI side, and where. This is the learning record;
the applied result is `projects/bhishma.md`.

## How It Started

Pavan became interested in AI after the Privy Stays website work. JD Sir set him
a personal target — build your own AI assistant — and that became Bhishma.
Because he already knew Python, the learning went straight into the AI-specific
layers rather than starting with the language.

He also purchased a course for this. The learning is ongoing.

## Core Concepts Studied

### Model behaviour

- Tokens, and how token usage drives cost
- Incremental generation, and why replies stream
- The difference between a model's training knowledge and live information
- Small-model behaviour, and why prompt length affects instruction-following

### Embeddings and retrieval

- Vector embeddings and what similarity actually measures
- Why similarity cannot distinguish a restatement from a contradiction
- Chunking, retrieval, ranking and grounding
- Hybrid retrieval — combining semantic, lexical and structural signals
- Why an identifier defeats semantic search, and lexical matching rescues it

### Agents

- Agentic AI and what makes a system an agent rather than a chatbot
- Tool calling and the agent loop
- Orchestration — deciding what a turn needs before doing it
- Memory design: long-term memory versus conversation context
- Context-window management and token budgeting

### Engineering around the model

- API integration through an OpenAI-compatible endpoint
- FastAPI and Pydantic for typed boundaries
- Failure handling: timeouts, quota exhaustion, and degrading instead of failing
- Privacy and safety: treating stored text and tool output as data, not
  instructions
- Cost control on a free-tier key

### Platforms and providers

- Google Gemini, including the OpenAI-compatible endpoint
- Hugging Face
- Claude, used as a coding assistant during Privy Stays and Bhishma work

## How Pavan Prefers to Learn This

Consistent with `preferences/learning-style.md`, he asks for:

- Full flowcharts and diagrams, start to end
- Practical examples rather than theory first
- "What data do I need in order to understand this?"
- Comparisons to what he already knows — FastAPI against Spring Boot, Pydantic
  against Java DTO validation, RAG as "searching Bhishma's knowledge before
  answering", a vector database as "searching by meaning rather than exact words"

## Corrections to Earlier Understanding

Two things Pavan believed earlier that the finished implementation changed. Both
are worth remembering, because the earlier version is the intuitive one.

1. **Capabilities are not a fallback chain.** The original design was
   "Memory → RAG → Tools → LLM". The built system selects each capability
   independently from the evidence for it, so a turn can use none, one or
   several. A chain would have made every personal question pay for memory
   first, whether or not memory was relevant.
2. **A router model is the wrong answer.** Asking the model "should I search?"
   doubles the chat requests for every message. Deterministic local rules are
   both cheaper and more testable.

## Current Learning Priorities

From `career/learning-progress.md` and `career/skills-matrix.md`:

1. Advanced Python and maintainable package design
2. FastAPI authentication and authorisation
3. PostgreSQL indexing, transactions and query optimisation
4. Docker and reproducible deployment
5. Background jobs, queues, caching and rate limiting
6. Logging, metrics, tracing and production debugging
7. LLM evaluation and prompt regression testing
8. RAG evaluation and retrieval-quality measurement
9. Backend and AI system-design interviews

## Details to Confirm Later

- The name and provider of the purchased AI course, and how far through it he is
- Whether any evaluation or benchmarking work has been done yet, as opposed to
  planned
