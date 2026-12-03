"""Dividing one turn's context budget between the things competing for it.

Before this phase there was a single history budget and everything else was
free. That worked while "everything else" was a handful of memories. With a
summary, conversation facts, personal memories and a profile all wanting
space, one budget means whichever section is assembled first silently starves
the others.

So the budget is split by share, and — this is the part that matters — unused
share is given back. A conversation with no summary yet should not run a
shorter raw window because it is holding space for a summary that does not
exist; that would make early conversations worse in exchange for nothing.

The shares below are starting points chosen from what these sections actually
cost when measured, not from theory:

* the raw window is the largest because it is the only section that carries
  nuance, pronouns and half-finished threads;
* the summary is second because it stands in for everything the window
  dropped;
* facts are small by nature — a handful of short verbatim lines;
* memories were measured at 30-60 tokens each, and the retrieval limit is 5;
* the profile is one line.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.sessions.windowing import estimate_tokens

# Fractions of the *available* budget, after the fixed reservations below.
#
# Step 6 added knowledge and rescaled the rest rather than squeezing them.
# The numbers were chosen so the give-back mechanism reproduces the previous
# proportions almost exactly on a turn carrying no knowledge: with knowledge
# absent the present shares total 0.84, so recent gets 0.38/0.84 = 45.2%
# against the 45% it had before. A turn that retrieves nothing therefore
# behaves as it always did, which is what makes this change safe to make to a
# working system.
SHARE_RECENT = 0.38
SHARE_SUMMARY = 0.18
SHARE_KNOWLEDGE = 0.16
SHARE_MEMORIES = 0.12
SHARE_FACTS = 0.08
SHARE_PROFILE = 0.04
SHARE_BUFFER = 0.04

# What the system prompt costs. Measured, not guessed, and re-measured
# whenever the prompt changes.
#
# Re-measured October 2026, after the prompt was rewritten and the scope policy
# gained its "do not recite the rules" line: an assembled prompt runs about
# 1,962 tokens on a direct turn and about 2,053 with memory rules and a memory
# block. The previous value of 1800 was left over from a shorter prompt and had
# silently become an under-estimate, which handed every turn roughly 150-250
# tokens of budget that did not exist.
#
# Rounded up so the estimate errs towards leaving room rather than overflowing.
INSTRUCTION_RESERVE_TOKENS = 2200

# The floor below which a raw window stops being useful. If the arithmetic
# ever leaves less than this, something upstream is misconfigured, and sending
# three messages of history is worse than admitting it.
MIN_RECENT_TOKENS = 500


@dataclass(frozen=True, slots=True)
class ContextBudget:
    """One turn's token allowance, section by section."""

    total: int
    instructions: int
    current_message: int
    recent: int
    summary: int
    knowledge: int
    facts: int
    memories: int
    profile: int
    buffer: int

    @property
    def allocated(self) -> int:
        return (
            self.instructions
            + self.current_message
            + self.recent
            + self.summary
            + self.knowledge
            + self.facts
            + self.memories
            + self.profile
            + self.buffer
        )

    def render(self) -> str:
        return (
            f"context budget {self.total} tokens: "
            f"instructions {self.instructions}, message {self.current_message}, "
            f"recent {self.recent}, summary {self.summary}, "
            f"knowledge {self.knowledge}, facts {self.facts}, "
            f"memories {self.memories}, profile {self.profile}, "
            f"buffer {self.buffer}"
        )


def text_tokens(text: str) -> int:
    """Estimated cost of a block of text, using the session estimator."""
    if not text:
        return 0
    return estimate_tokens({"content": text})


def allocate(
    *,
    total: int,
    message: str,
    has_summary: bool,
    has_facts: bool,
    has_memories: bool,
    has_profile: bool,
    has_knowledge: bool = False,
    instruction_reserve: int = INSTRUCTION_RESERVE_TOKENS,
) -> ContextBudget:
    """Split `total` between the sections that actually have content.

    The current message is reserved at its true cost and never scaled: it is
    the thing being answered, and a turn that trims the question to fit the
    context has failed at the only job it had. If the message alone will not
    fit, the caller rejects the input rather than truncating it — see
    `MessageTooLargeError`.
    """
    message_tokens = text_tokens(message)
    available = max(0, total - instruction_reserve - message_tokens)

    # Only sections with something to say hold a share. This is what lets a
    # conversation with no summary spend the summary's 20% on raw history.
    shares: dict[str, float] = {"recent": SHARE_RECENT, "buffer": SHARE_BUFFER}
    if has_summary:
        shares["summary"] = SHARE_SUMMARY
    if has_knowledge:
        # Only when retrieval actually found something. A question the
        # knowledge base cannot answer should not shrink the raw window in
        # order to hold space for passages that do not exist.
        shares["knowledge"] = SHARE_KNOWLEDGE
    if has_facts:
        shares["facts"] = SHARE_FACTS
    if has_memories:
        shares["memories"] = SHARE_MEMORIES
    if has_profile:
        shares["profile"] = SHARE_PROFILE

    scale = sum(shares.values())
    portions = {name: int(available * share / scale) for name, share in shares.items()}

    return ContextBudget(
        total=total,
        instructions=instruction_reserve,
        current_message=message_tokens,
        recent=portions.get("recent", 0),
        summary=portions.get("summary", 0),
        knowledge=portions.get("knowledge", 0),
        facts=portions.get("facts", 0),
        memories=portions.get("memories", 0),
        profile=portions.get("profile", 0),
        buffer=portions.get("buffer", 0),
    )


def fit(text: str, budget: int) -> str:
    """Trim a rendered block to a token budget, cutting whole lines.

    Line-wise rather than character-wise on purpose. Every block rendered in
    this package is a list of discrete items, and half an identifier is worse
    than no identifier — it looks like a value and is not one.
    """
    if not text or budget <= 0:
        return "" if budget <= 0 else text
    if text_tokens(text) <= budget:
        return text

    lines = text.split("\n")
    # A closing tag is structure, not content: keep it whatever else goes.
    closing = lines[-1] if lines and lines[-1].startswith("</") else None
    body = lines[:-1] if closing else lines

    kept: list[str] = []
    used = 0
    for line in body:
        cost = text_tokens(line)
        if kept and used + cost > budget:
            break
        kept.append(line)
        used += cost

    if closing:
        kept.append(closing)
    return "\n".join(kept)
