"""The shape of a conversation summary.

A prose paragraph is the obvious design and the wrong one. Asked to compress
a long technical conversation into a paragraph, a small model reliably keeps
the narrative and drops precisely what continuation depends on: the decision
that was made, the constraint that rules an approach out, the question still
open. Naming those as separate fields makes the model fill them in rather
than hope they survive the prose.

The schema is deliberately small. It is a conversation summary, not a
project-management system.
"""

from __future__ import annotations

import re
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator

# Bounds on what the summariser may return. These are not style preferences:
# an unbounded list is how a "summary" grows into a second transcript, and a
# summary that grows without limit defeats the entire point of having one.
MAX_OVERVIEW_CHARS = 1200
MAX_GOAL_CHARS = 240
MAX_ITEM_CHARS = 300
MAX_DECISIONS = 12
MAX_CONSTRAINTS = 10
MAX_FACTS = 12
MAX_UNRESOLVED = 10

# Things that stop meaning anything the moment they are paraphrased. A
# summariser that turns "the property ID is 35658" into "a property ID was
# discussed" has deleted the only part that mattered, so text matching this is
# stored verbatim and treated as higher-value.
IDENTIFIER_PATTERN = re.compile(
    r"(?:/[\w./{}-]+"                # API routes and paths
    r"|\b\w+\.(?:py|ts|tsx|js|json|sql|md|toml)\b"  # file names
    r"|\b[A-Z][A-Z0-9_]{3,}\b"              # env vars, error codes
    r"|\b\d{3,}\b)"                         # ids and long numbers
)


def has_identifier(text: str) -> bool:
    return bool(IDENTIFIER_PATTERN.search(text))


# Bumped when the meaning of the fields changes, so an old row can be told
# apart from a new one and regenerated rather than silently misread.
SUMMARY_SCHEMA_VERSION = 1


class DecisionState(str, Enum):
    """How settled a decision is.

    The distinction exists because losing it is actively harmful. "Maybe we
    could use Redis" compressed to "Decision: use Redis" is a summariser
    inventing a commitment the user never made, and every later turn inherits
    the mistake.
    """

    considered = "considered"
    proposed = "proposed"
    decided = "decided"
    rejected = "rejected"


class Decision(BaseModel):
    """One choice the conversation made, with its epistemic state."""

    model_config = {"extra": "ignore"}

    subject: str = Field(min_length=1, max_length=MAX_ITEM_CHARS)
    state: DecisionState = DecisionState.decided

    @field_validator("subject", mode="before")
    @classmethod
    def _clean(cls, value: object) -> object:
        return _tidy(value)

    def render(self) -> str:
        return f"{self.state.value.capitalize()}: {self.subject}"


class ConversationSummaryData(BaseModel):
    """The validated payload produced by one summarisation checkpoint."""

    model_config = {"extra": "ignore"}

    overview: str = Field(default="", max_length=MAX_OVERVIEW_CHARS)
    current_goal: str | None = Field(default=None, max_length=MAX_GOAL_CHARS)
    decisions: list[Decision] = Field(default_factory=list, max_length=MAX_DECISIONS)
    constraints: list[str] = Field(default_factory=list, max_length=MAX_CONSTRAINTS)
    important_facts: list[str] = Field(default_factory=list, max_length=MAX_FACTS)
    unresolved_items: list[str] = Field(default_factory=list, max_length=MAX_UNRESOLVED)

    @field_validator("overview", "current_goal", mode="before")
    @classmethod
    def _clean_text(cls, value: object) -> object:
        return _tidy(value)

    @field_validator("constraints", "important_facts", "unresolved_items", mode="before")
    @classmethod
    def _clean_list(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        cleaned: list[str] = []
        seen: set[str] = set()
        for entry in value:
            text = _tidy(entry)
            if not isinstance(text, str) or not text:
                continue
            text = text[:MAX_ITEM_CHARS]
            key = text.casefold()
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(text)
        return cleaned

    @model_validator(mode="after")
    def _blank_goal_is_no_goal(self) -> ConversationSummaryData:
        # "" and None mean the same thing here, and letting both exist would
        # put an empty "Current goal:" line into the rendered block.
        if not self.current_goal:
            object.__setattr__(self, "current_goal", None)
        return self

    @property
    def is_empty(self) -> bool:
        """Whether this carries nothing worth persisting."""
        return not (
            self.overview
            or self.current_goal
            or self.decisions
            or self.constraints
            or self.important_facts
            or self.unresolved_items
        )

    def active_decisions(self) -> list[Decision]:
        """Decisions that still stand, in the order the summariser gave them."""
        return [item for item in self.decisions if item.state is not DecisionState.rejected]

    def rejected_decisions(self) -> list[Decision]:
        return [item for item in self.decisions if item.state is DecisionState.rejected]


def _tidy(value: object) -> object:
    """Trim a model-produced string and drop the ways it says "nothing"."""
    if not isinstance(value, str):
        return value
    text = re.sub(r"\s+", " ", value).strip()
    if text.casefold() in {"", "none", "n/a", "na", "null", "unknown", "-"}:
        return ""
    return text
