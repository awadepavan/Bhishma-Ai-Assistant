"""Web search through Tavily.

Off until `TAVILY_API_KEY` is set. Without a key the tool is not offered to
the model at all, and routing marks a search request as needing a capability
Bhishma does not have — so the reply says it cannot search, rather than
presenting remembered facts as today's news.

Request and response fields follow Tavily's documentation:
https://docs.tavily.com/documentation/api-reference/endpoint/search

Tavily can also return an LLM-written `answer`. It is deliberately not
requested: the model should reason over sources it can cite, not over another
model's summary of them.
"""

from __future__ import annotations

from typing import Literal, Protocol

import httpx
from pydantic import BaseModel

from app.tools.base import ToolError, ToolTimeoutError, ToolUnavailableError

TAVILY_URL = "https://api.tavily.com/search"
SOURCE = "Tavily web search"

MAX_QUERY_CHARS = 300
MAX_RESULTS = 5
MAX_SNIPPET_CHARS = 500

SearchTopic = Literal["general", "news"]
SearchRecency = Literal["any", "day", "week", "month", "year"]


class SearchHit(BaseModel):
    title: str
    url: str
    snippet: str
    published_date: str | None = None


class SearchResults(BaseModel):
    query: str
    topic: str
    results: list[SearchHit]


class WebSearchProvider(Protocol):
    name: str

    async def search(
        self, query: str, *, topic: SearchTopic, recency: SearchRecency
    ) -> SearchResults: ...


def clean_query(query: str) -> str:
    text = " ".join((query or "").split())
    if not text:
        raise ToolError("A search query is required.")
    return text[:MAX_QUERY_CHARS]


class TavilySearchProvider:
    name = "tavily"

    def __init__(
        self,
        api_key: str,
        *,
        timeout: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ToolUnavailableError("Web search is not configured.")
        self._api_key = api_key
        self._timeout = timeout
        self._transport = transport

    async def search(
        self, query: str, *, topic: SearchTopic = "general", recency: SearchRecency = "any"
    ) -> SearchResults:
        text = clean_query(query)
        body: dict[str, object] = {
            "query": text,
            "topic": topic,
            "max_results": MAX_RESULTS,
            "search_depth": "basic",
            "include_answer": False,
        }
        if recency != "any":
            body["time_range"] = recency

        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, transport=self._transport
            ) as client:
                response = await client.post(
                    TAVILY_URL,
                    json=body,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                )
                response.raise_for_status()
                payload = response.json()
        except httpx.TimeoutException as exc:
            raise ToolTimeoutError("The search service did not respond in time.") from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (401, 403):
                raise ToolUnavailableError("Web search is not authorised.") from exc
            if status == 429:
                raise ToolError("The search service is rate-limiting requests.") from exc
            raise ToolError(f"The search service returned an error ({status}).") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ToolError("The search service could not be reached.") from exc

        hits = []
        for item in (payload.get("results") or [])[:MAX_RESULTS]:
            url = str(item.get("url") or "")
            if not url.startswith(("http://", "https://")):
                continue
            snippet = " ".join(str(item.get("content") or "").split())
            hits.append(
                SearchHit(
                    title=str(item.get("title") or url)[:200],
                    url=url,
                    snippet=snippet[:MAX_SNIPPET_CHARS],
                    published_date=item.get("published_date"),
                )
            )
        return SearchResults(query=text, topic=topic, results=hits)
