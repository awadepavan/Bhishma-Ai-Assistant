"""A deterministic summariser for tests and offline demos.

It reads the transcript with regular expressions rather than a model, which
makes it fast, free and repeatable — a test that passes or fails depending on
sampling is worse than no test.

Its limits should be stated plainly: this is a stand-in for a summariser, not
one. It recognises a handful of English phrasings ("let's use X", "actually,
X instead") and copies anything that looks like an identifier. That is enough
to exercise everything around it — coverage markers, incremental compaction,
decision reversal, budget allocation, failure handling — offline. Whether a
real model summarises well is a live-verification question, and is checked
there.
"""

from __future__ import annotations

import re

from app.conversation.schemas import (
    IDENTIFIER_PATTERN,
    MAX_CONSTRAINTS,
    MAX_DECISIONS,
    MAX_FACTS,
    MAX_UNRESOLVED,
    ConversationSummaryData,
    Decision,
    DecisionState,
)
from app.conversation.summariser import InvalidSummaryError, SummaryRequest
from app.exceptions import NetworkError

# A line is a decision when it announces a choice...
_DECIDED = re.compile(
    r"\b(?:we(?:'| a)?ll use|let'?s use|we are using|we're using|going with|"
    r"decided (?:to|on)|chosen?:|use)\b\s+(?P<subject>[^.!?\n]{2,120})",
    re.IGNORECASE,
)
# ...merely floats one...
_CONSIDERED = re.compile(
    r"\b(?:maybe|perhaps|we could|could use|what about|investigate|"
    r"look(?:ing)? into|consider(?:ing)?)\b\s+(?P<subject>[^.!?\n]{2,120})",
    re.IGNORECASE,
)
# ...or withdraws one.
_REJECTED = re.compile(
    r"\b(?:reject(?:ed|ing)?|drop(?:ping|ped)?|not using|don'?t use|no longer|"
    r"instead of|abandon(?:ed)?|scrap)\b\s+(?P<subject>[^.!?\n]{2,120})",
    re.IGNORECASE,
)
_CONSTRAINT = re.compile(
    r"\b(?:must|must not|never|always|do not|don'?t|cannot|can'?t|required?)\b",
    re.IGNORECASE,
)
_QUESTION = re.compile(r"[^.!?\n]{6,160}\?")

_FILLER = re.compile(
    r"^(?:thanks?|thank you|ok(?:ay)?|sure|got it|great|cool|hi|hello|"
    r"yes|no|yep|nope|perfect|nice)\b[\s.!]*$",
    re.IGNORECASE,
)

_SPEAKER = re.compile(r"^\s*(?:\[\d+\]\s*)?(user|assistant)\s*:\s*", re.IGNORECASE)


class FakeSummariser:
    """Rule-based, deterministic, offline."""

    def __init__(self, *, name: str = "fake-summariser") -> None:
        self._name = name
        self.calls = 0
        self.requests: list[SummaryRequest] = []

    @property
    def name(self) -> str:
        return self._name

    async def summarise(self, request: SummaryRequest) -> ConversationSummaryData:
        self.calls += 1
        self.requests.append(request)

        previous = request.previous or ConversationSummaryData()
        decisions = {item.subject.casefold(): item for item in previous.decisions}
        constraints = list(previous.constraints)
        facts = list(previous.important_facts)
        unresolved = list(previous.unresolved_items)
        goal = previous.current_goal
        topics: list[str] = []

        for line in _user_lines(request.transcript):
            # A line that hedges is not also a line that decides. Without this
            # test, "maybe we could use Redis" matches both the considered
            # pattern and the bare "use X" decided pattern, and the summary
            # ends up recording a commitment nobody made — the exact
            # hallucination the epistemic states exist to prevent.
            hedged = _CONSIDERED.search(line) is not None
            for state, pattern in (
                (DecisionState.rejected, _REJECTED),
                (DecisionState.decided, _DECIDED),
                (DecisionState.considered, _CONSIDERED),
            ):
                if hedged and state is DecisionState.decided:
                    continue
                for match in pattern.finditer(line):
                    subject = _clean(match.group("subject"))
                    if not subject:
                        continue
                    key = subject.casefold()
                    # A later mention overwrites an earlier one, which is what
                    # makes a reversal resolve instead of leaving the
                    # conversation holding two contradicting decisions.
                    existing = decisions.get(key)
                    if existing is None or existing.state is not DecisionState.rejected:
                        decisions[key] = Decision(subject=subject, state=state)
                    elif state is DecisionState.decided:
                        decisions[key] = Decision(subject=subject, state=state)
                    if state is DecisionState.rejected:
                        _reject_alternatives(decisions, subject)

            if _CONSTRAINT.search(line):
                _add(constraints, _clean(line), MAX_CONSTRAINTS)

            if IDENTIFIER_PATTERN.search(line):
                # Stored verbatim. Rewording is exactly how an id gets lost.
                _add(facts, _clean(line), MAX_FACTS)

            for question in _QUESTION.findall(line):
                _add(unresolved, _clean(question), MAX_UNRESOLVED)

            topics.append(_clean(line))

        # Answered questions leave the open list.
        answered = " ".join(topics).casefold()
        unresolved = [item for item in unresolved if not _looks_answered(item, answered)]

        if topics:
            goal = topics[-1][:200] or goal

        overview = _overview(previous.overview, topics, request)

        summary = ConversationSummaryData(
            overview=overview,
            current_goal=goal,
            decisions=list(decisions.values())[-MAX_DECISIONS:],
            constraints=constraints,
            important_facts=facts,
            unresolved_items=unresolved,
        )
        if summary.is_empty:
            # Nothing worth recording; the caller keeps the previous summary.
            raise InvalidSummaryError(detail="nothing summarisable in this range")
        return summary


class BrokenSummariser:
    """Returns output that cannot be parsed, for the rollback path."""

    def __init__(self, *, reply: str = "I'm sorry, I can't do that.") -> None:
        self.reply = reply
        self.calls = 0

    @property
    def name(self) -> str:
        return "broken-summariser"

    async def summarise(self, request: SummaryRequest) -> ConversationSummaryData:
        from app.conversation.summariser import parse_summary

        self.calls += 1
        return parse_summary(self.reply)


class FailingSummariser:
    """Raises the way an unreachable or out-of-quota provider does."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error or NetworkError("the summary provider is unreachable")
        self.calls = 0

    @property
    def name(self) -> str:
        return "failing-summariser"

    async def summarise(self, request: SummaryRequest) -> ConversationSummaryData:
        self.calls += 1
        raise self.error


class ScriptedSummariser:
    """Returns summaries handed to it, in order. For exact-shape assertions."""

    def __init__(self, results: list[ConversationSummaryData]) -> None:
        self.results = list(results)
        self.calls = 0
        self.requests: list[SummaryRequest] = []

    @property
    def name(self) -> str:
        return "scripted-summariser"

    async def summarise(self, request: SummaryRequest) -> ConversationSummaryData:
        self.calls += 1
        self.requests.append(request)
        if not self.results:
            raise InvalidSummaryError(detail="script exhausted")
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


# --- helpers --------------------------------------------------------------


def _user_lines(transcript: str) -> list[str]:
    """Non-filler lines, with the speaker prefix removed.

    Only the user's turns are read. The assistant restating a decision is not
    independent evidence that it was made, and treating it as such is how a
    summary comes to record something only the assistant ever said.
    """
    lines: list[str] = []
    for raw in transcript.splitlines():
        match = _SPEAKER.match(raw)
        if match is None or match.group(1).lower() != "user":
            continue
        line = raw[match.end() :].strip()
        if not line or _FILLER.match(line):
            continue
        lines.append(line)
    return lines


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" .,;:-")


def _add(target: list[str], value: str, limit: int) -> None:
    """Append if new, and keep the newest `limit` — bounded by construction."""
    if not value:
        return
    lowered = value.casefold()
    for existing in target:
        if existing.casefold() == lowered:
            return
    target.append(value)
    while len(target) > limit:
        target.pop(0)


def _reject_alternatives(decisions: dict[str, Decision], subject: str) -> None:
    """A rejection of X also unseats any standing decision that mentions X."""
    words = {word for word in re.findall(r"\w+", subject.casefold()) if len(word) > 3}
    if not words:
        return
    for key, decision in list(decisions.items()):
        if decision.state is not DecisionState.decided:
            continue
        if words & {word for word in re.findall(r"\w+", key) if len(word) > 3}:
            decisions[key] = Decision(subject=decision.subject, state=DecisionState.rejected)


def _looks_answered(question: str, transcript: str) -> bool:
    """Crude: an open item whose subject stops being mentioned is dropped."""
    words = [word for word in re.findall(r"\w+", question.casefold()) if len(word) > 4]
    return bool(words) and not any(word in transcript for word in words)


_OPENING = re.compile(r"It began with: (?P<opening>.+?)\.\s*(?:Most recently:|$)")


def _overview(previous: str, topics: list[str], request: SummaryRequest) -> str:
    """A bounded overview: the previous one, re-anchored to the new range.

    Two properties matter, and they pull against each other.

    It must not concatenate — appending each checkpoint's material is how a
    summary grows by a few hundred tokens every time and eventually becomes the
    transcript it was meant to replace.

    But it must carry the opening forward. A 200-turn simulation caught this:
    rebuilding the overview purely from the current range meant "our project
    codename is Falcon", said in message 1, survived one checkpoint and then
    vanished at the second. Losing the first thing said is precisely the
    failure this phase exists to fix, so the opening is preserved across
    checkpoints while the rest is replaced.
    """
    carried = _OPENING.search(previous)
    subject = carried.group("opening") if carried else (topics[0] if topics else previous)
    parts = [
        f"Conversation covering messages 1-{request.covered_through}.",
    ]
    if subject:
        parts.append(f"It began with: {subject[:200]}.")
    if len(topics) > 1:
        parts.append(f"Most recently: {topics[-1][:200]}.")
    return " ".join(parts)[:1000]
