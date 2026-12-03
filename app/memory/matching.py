"""Confidence tiers for destructive memory operations.

Phase 4 forgot whichever memory scored highest, which silently deactivated the
wrong fact when two were plausible. Deleting the wrong memory is worse than
asking, so matching now returns one of three outcomes and the caller must
handle ambiguity explicitly.

All thresholds are deterministic constants: no model call scores these.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

from app.memory.retrieval import ScoredMemory

logger = logging.getLogger(__name__)

# A match this strong is acted on directly.
HIGH_CONFIDENCE = 0.55
# Below this a memory is not a plausible target at all.
MINIMUM_CONSIDERED = 0.30
# The winner must beat the runner-up by this much to be considered unambiguous.
DECISIVE_MARGIN = 0.12


class MatchOutcome(str, Enum):
    unambiguous = "unambiguous"    # act now
    ambiguous = "ambiguous"        # ask the user which one
    no_match = "no_match"          # nothing plausible; do nothing


@dataclass(frozen=True, slots=True)
class MatchDecision:
    outcome: MatchOutcome
    best: ScoredMemory | None = None
    candidates: tuple[ScoredMemory, ...] = ()

    @property
    def should_act(self) -> bool:
        return self.outcome is MatchOutcome.unambiguous and self.best is not None


def resolve_match(scored: list[ScoredMemory]) -> MatchDecision:
    """Decide whether a destructive action may proceed.

    Rules, in order:

    * Nothing above `MINIMUM_CONSIDERED` -> no_match.
    * Exactly one plausible candidate, scoring at least `HIGH_CONFIDENCE` ->
      unambiguous.
    * Several plausible candidates, but the best beats the next by
      `DECISIVE_MARGIN` -> unambiguous.
    * Otherwise -> ambiguous. The caller asks; nothing is changed.
    """
    plausible = sorted(
        (item for item in scored if item.score >= MINIMUM_CONSIDERED),
        key=lambda item: item.score,
        reverse=True,
    )

    if not plausible:
        return MatchDecision(MatchOutcome.no_match)

    best = plausible[0]

    if len(plausible) == 1:
        if best.score >= HIGH_CONFIDENCE:
            return MatchDecision(MatchOutcome.unambiguous, best, (best,))
        # A single weak candidate is still a guess. Confirm rather than assume.
        return MatchDecision(MatchOutcome.ambiguous, best, tuple(plausible))

    runner_up = plausible[1]
    if best.score >= HIGH_CONFIDENCE and (best.score - runner_up.score) >= DECISIVE_MARGIN:
        return MatchDecision(MatchOutcome.unambiguous, best, tuple(plausible))

    logger.info(
        "Ambiguous memory match: %d candidates, top scores %.3f / %.3f",
        len(plausible),
        best.score,
        runner_up.score,
    )
    return MatchDecision(MatchOutcome.ambiguous, best, tuple(plausible[:5]))
