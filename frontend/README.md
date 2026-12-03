# Bhishma — web interface

The web client for Bhishma, a private personal AI assistant with long-term
memory.

It talks to the backend **only** through the public `/api/v1` HTTP API. It has
no knowledge of the Agents SDK, the model provider, SQLAlchemy, tool calls, or
how memory is scored and stored — and it must not grow any. No provider
credential ever reaches the browser.

## Requirements

- Node.js 20+
- The Bhishma FastAPI backend running (see the repository root README)

## Setup

```bash
npm install
cp .env.example .env.local
```

`.env.local` holds the one public variable there is:

```env
NEXT_PUBLIC_BHISHMA_API_URL=http://127.0.0.1:8000/api/v1
```

> The backend allows `http://localhost:3000` and `http://127.0.0.1:3000` by
> default. Serving this app on another port means adding that origin to
> `CORS_ORIGINS` in the backend's `.env`, or the browser's preflight for
> `POST /chat/stream` will be rejected.

## Running

```bash
npm run dev        # http://localhost:3000
npm run build
npm run start
```

## Checks

```bash
npm run typecheck  # tsc --noEmit
npm run lint       # eslint
npm test           # vitest — unit and component tests
npm run test:e2e   # playwright — browser tests against a mocked backend
```

**None of these consume provider quota.** Every API response is either mocked
or intercepted.

### Live verification

`npm run test:live` drives the real UI against a running backend and a real
provider key, and therefore **does** consume quota (five model requests). It is
deliberately separate, with its own config, so it can never run by accident.

```bash
# terminal 1 — from the repository root
.venv/Scripts/python.exe -m uvicorn app.main:app

# terminal 2
npm run build && npm run start

# terminal 3
npm run test:live
```

## Structure

```
app/                     App Router routes
  (app)/                 route group wrapped in the sidebar shell
    chat/                new chat, and /chat/[conversationId]
    memories/ profile/ settings/
components/
  chat/                  message list, composer, markdown, code blocks
  sidebar/               conversation list, rename and delete dialogs
  memories/ profile/ settings/ layout/ ui/
hooks/
  use-chat.ts            message state and the rules of a turn
  use-bhishma-stream.ts  the streaming state machine
lib/
  api/                   the only place that talks HTTP
  sse/                   buffered SSE frame parser and event mapping
  utils/                 date grouping, category labels
types/                   the public API contract, as TypeScript
```

## Notes

- **Streaming** uses `fetch` with a `ReadableStream`, not `EventSource`:
  the backend streams over `POST`, which `EventSource` cannot issue.
- **The SSE parser is buffered.** One network chunk is never assumed to be one
  event, and `TextDecoder` streaming keeps multi-byte characters intact across
  chunk boundaries. Only `done` and `error` end a stream.
- **Markdown is rendered without raw HTML.** `rehype-raw` is deliberately
  absent and nothing uses `dangerouslySetInnerHTML`, so HTML inside a response
  is shown as text rather than executed.
- **Conversations are created lazily**, by the first message. The URL is then
  rewritten with `history.replaceState` so the reply keeps streaming.
- **The backend is the source of truth.** `localStorage` holds only the theme.
