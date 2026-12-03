"""A synthetic knowledge base and a labelled query set, for measuring retrieval.

Entirely invented. The user's real documents are personal and are never
committed to a test fixture (§44), so this corpus imitates their *shape*
instead: the same four-ish categories, the same nested headings, the same
mixture of prose sections and metadata-style one-liners, and the same kind of
technical identifiers.

The shape is what matters. `orion.md` carries a two-token `Project Name`
section precisely because the real `bhishma.md` does, and that is the ranking
case §50 asks to be tested.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- documents -------------------------------------------------------------

ORION = """# Orion Platform

## Project Name

Orion

## Purpose

Orion is a scheduling platform for small clinics. It replaces a paper diary
with something patients can book from their phones, and it is the main system
the team maintains day to day.

## Architecture

### Backend

The backend is written in FastAPI and serves a JSON API. Requests are
validated with Pydantic models before they reach any handler.

### Frontend

The frontend is a Next.js application using the App Router and server
components where the page allows it.

### Database

Data lives in PostgreSQL. Migrations are managed with Alembic and every
schema change ships as a reviewed migration file.

## Deployment

Orion is deployed to a single virtual machine behind nginx. Releases are
manual and deliberately boring.
"""

ATLAS = """# Atlas Reporting

## Project Name

Atlas

## Purpose

Atlas turns the scheduling data Orion collects into weekly reports for clinic
managers. It reads from a replica and never writes to the booking database.

## Architecture

### Backend

Atlas is a Django application. It was written before the team settled on
FastAPI and has not been worth rewriting.

### Charts

Charts are rendered server side and delivered as static images, because the
managers reading them mostly print the report.
"""

PYTHON = """# Python Notes

## Decorators

A decorator is a callable that takes a function and returns a replacement for
it. The at-sign syntax is only shorthand for reassigning the name.

## Generators

A generator function uses yield and produces values lazily, one at a time,
without building the whole sequence in memory first.

## Type Hints

Annotations describe what a function expects and returns. They are not
enforced at runtime; a type checker reads them instead.
"""

STYLE = """# Working Style

## Learning Style

Concrete examples first, theory afterwards. A worked example that runs is
worth more than three paragraphs describing what it would do.

## Answer Length

Short answers, expanded only when asked. Long preambles are unwelcome.

## Review Habits

Changes are read before they are merged, and a failing test is treated as a
finding rather than an inconvenience.
"""

ENDPOINTS = """# Service Reference

## Chat Endpoint

The streaming chat route is /api/v1/chat/stream and it returns server-sent
events. A non-streaming variant exists at /api/v1/chat for scripts.

## Embedding Model

Vectors are produced by gemini-embedding-001 at 768 dimensions and stored in
the knowledge_embeddings table.

## Property Records

The demonstration property record used in every fixture has Property ID 35658
and should not be confused with the live records.
"""

CORPUS: dict[str, str] = {
    "projects/orion.md": ORION,
    "projects/atlas.md": ATLAS,
    "learning/python.md": PYTHON,
    "preferences/style.md": STYLE,
    "reference/endpoints.md": ENDPOINTS,
}


def write_corpus(root) -> None:
    """Write the fixture knowledge base under `root`."""
    for relative_path, text in CORPUS.items():
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


# --- labelled queries ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EvalQuery:
    """A query and the heading trail that should answer it.

    Matched on the heading trail rather than a chunk id, because a chunk id is
    a hash: if chunking ever changes, a test keyed on one fails for a reason
    that has nothing to do with retrieval quality.
    """

    query: str
    expected_heading: str
    kind: str

    def matches(self, heading_trail: str) -> bool:
        return heading_trail == self.expected_heading


# Chosen to cover the categories §46 asks for. Every expected answer is
# unambiguous on reading the corpus above — a query with two defensible
# answers measures the labeller, not the retriever.
EVAL_QUERIES: tuple[EvalQuery, ...] = (
    # exact wording
    EvalQuery("What is a decorator?", "Python Notes > Decorators", "exact"),
    EvalQuery("Generators", "Python Notes > Generators", "exact"),
    EvalQuery(
        "Where is Orion deployed?", "Orion Platform > Deployment", "exact"
    ),
    # paraphrase — no shared vocabulary with the section body
    EvalQuery(
        "How should replies be written for me?",
        "Working Style > Answer Length",
        "paraphrase",
    ),
    EvalQuery(
        "What is the best way to teach me something new?",
        "Working Style > Learning Style",
        "paraphrase",
    ),
    # document-name queries
    EvalQuery(
        "learning style", "Working Style > Learning Style", "document-name"
    ),
    # heading-name queries
    EvalQuery(
        "Orion frontend",
        "Orion Platform > Architecture > Frontend",
        "heading-name",
    ),
    EvalQuery(
        "Atlas charts", "Atlas Reporting > Charts", "heading-name"
    ),
    EvalQuery(
        "type hints", "Python Notes > Type Hints", "heading-name"
    ),
    # cross-document ambiguity: two projects, both with a Backend section
    EvalQuery(
        "What backend does Orion use?",
        "Orion Platform > Architecture > Backend",
        "ambiguous",
    ),
    EvalQuery(
        "What backend does Atlas use?",
        "Atlas Reporting > Architecture > Backend",
        "ambiguous",
    ),
    # technical identifiers
    EvalQuery(
        "/api/v1/chat/stream", "Service Reference > Chat Endpoint", "identifier"
    ),
    EvalQuery(
        "gemini-embedding-001",
        "Service Reference > Embedding Model",
        "identifier",
    ),
    EvalQuery("35658", "Service Reference > Property Records", "identifier"),
    EvalQuery(
        "knowledge_embeddings table",
        "Service Reference > Embedding Model",
        "identifier",
    ),
    # metadata-style chunk: this one *should* win
    EvalQuery(
        "What is the project name of the scheduling platform?",
        "Orion Platform > Project Name",
        "metadata-chunk",
    ),
    # ...and this one should not
    EvalQuery("What is Orion?", "Orion Platform > Purpose", "metadata-chunk"),
    # short queries
    EvalQuery("PostgreSQL", "Orion Platform > Architecture > Database", "short"),
    EvalQuery("Next.js", "Orion Platform > Architecture > Frontend", "short"),
    # long natural question
    EvalQuery(
        "Which database does the clinic scheduling system store its data in?",
        "Orion Platform > Architecture > Database",
        "long",
    ),
)

# Queries that must return nothing at all. Not part of the recall metrics —
# they measure the opposite property, and averaging the two would hide both.
IRRELEVANT_QUERIES: tuple[str, ...] = (
    "How do I bake sourdough bread?",
    "quantum chromodynamics",
    "what is the weather in Lisbon",
)


# --- metrics ---------------------------------------------------------------


def recall_at(results: list[str], expected: str, k: int) -> float:
    """1.0 if the expected heading is in the top k, else 0.0."""
    return 1.0 if expected in results[:k] else 0.0


def reciprocal_rank(results: list[str], expected: str) -> float:
    """1/rank of the expected heading, or 0.0 if it is absent."""
    for index, heading in enumerate(results, start=1):
        if heading == expected:
            return 1.0 / index
    return 0.0


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Aggregate retrieval quality for one mode."""

    mode: str
    queries: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr: float

    def row(self) -> str:
        return (
            f"{self.mode:<12} {self.recall_at_1:>8.2f} {self.recall_at_3:>10.2f} "
            f"{self.recall_at_5:>10.2f} {self.mrr:>8.2f}"
        )


def score_run(mode: str, rankings: list[tuple[EvalQuery, list[str]]]) -> EvalReport:
    """Turn per-query heading rankings into one report."""
    if not rankings:
        return EvalReport(mode, 0, 0.0, 0.0, 0.0, 0.0)
    total = len(rankings)
    return EvalReport(
        mode=mode,
        queries=total,
        recall_at_1=sum(recall_at(r, q.expected_heading, 1) for q, r in rankings) / total,
        recall_at_3=sum(recall_at(r, q.expected_heading, 3) for q, r in rankings) / total,
        recall_at_5=sum(recall_at(r, q.expected_heading, 5) for q, r in rankings) / total,
        mrr=sum(reciprocal_rank(r, q.expected_heading) for q, r in rankings) / total,
    )
