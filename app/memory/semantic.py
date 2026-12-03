"""Deterministic safety checks for semantic deduplication.

Why this module exists
----------------------
Embedding similarity cannot tell a restatement from a contradiction. Measured
on the configured model, with cosine on unit vectors:

    "prefers practical programming examples"
        vs "learns best through hands-on coding examples"   0.856   duplicate
    "likes Python"        vs "dislikes Python"              0.866   opposite
    "does not like Java"  vs "likes Java"                   0.882   opposite

The contradictions score *higher* than the genuine duplicate. No threshold
separates them, so a system that merges on similarity alone will eventually
overwrite "does not like Java" with "likes Java" and call it deduplication.

Semantic similarity is therefore only ever used to *propose* a candidate pair.
Whether the pair may actually be merged is decided here, by rules that look at
polarity and subject rather than at distance. Everything in this module is
local and deterministic: no model request is involved in deciding what a
memory means.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from app.memory.normalization import content_tokens, normalize

# Explicit negation words. `normalize` strips punctuation, so "doesn't"
# arrives as "doesn t" and "n't" alone is not a reliable marker.
_NEGATION_WORDS = frozenset(
    {
        "not", "no", "never", "none", "cannot", "cant", "wont", "dont",
        "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "hasnt",
        "havent", "shouldnt", "wouldnt", "without", "neither", "nor",
    }
)

# Verbs and adjectives that carry negative polarity in their own right.
_NEGATIVE_VERBS = frozenset(
    {
        "dislikes", "dislike", "disliked", "hates", "hate", "hated",
        "avoids", "avoid", "avoided", "quit", "quits", "stopped", "stops",
        "abandoned", "abandons", "left", "dropped", "drops", "refuses",
        "refuse", "denies", "deny", "denied",
    }
)

# `normalize` strips the apostrophe but not the letters, so a contraction
# splits into two tokens with the "n" left on the first: "doesn't" becomes
# "doesn t", and "can't" becomes "can t". The optional "n" covers both.
_CONTRACTION_TAIL = re.compile(
    r"\b(?:do|does|did|is|are|was|were|has|have|had|can|could|should|would|wo|must|ai)n?\s+t\b"
)

# Antonym pairs that flip meaning without any negation word. Small and
# deliberate: a general antonym dictionary would produce false contradictions
# far more often than it would catch real ones.
_ANTONYMS: tuple[frozenset[str], ...] = (
    frozenset({"likes", "dislikes"}),
    frozenset({"loves", "hates"}),
    frozenset({"enjoys", "dislikes"}),
    frozenset({"prefers", "avoids"}),
    frozenset({"started", "stopped"}),
    frozenset({"began", "quit"}),
    frozenset({"remembers", "forgets"}),
    frozenset({"always", "never"}),
)


class Polarity(str, Enum):
    """Whether a statement asserts or denies."""

    positive = "positive"
    negative = "negative"


def polarity(text: str) -> Polarity:
    """Whether a statement affirms or denies its subject.

    Deliberately simple. It catches explicit negation words, split
    contractions and a short list of inherently negative verbs — which covers
    how people actually phrase a correction — without pretending to parse
    English.
    """
    normalized = normalize(text)
    if _CONTRACTION_TAIL.search(normalized):
        return Polarity.negative

    tokens = set(normalized.split())
    if tokens & _NEGATION_WORDS or tokens & _NEGATIVE_VERBS:
        return Polarity.negative
    return Polarity.positive


def has_opposed_terms(left: str, right: str) -> bool:
    """Do the two statements use a known antonym pair?

    "likes Python" and "dislikes Python" both read as statements about liking
    Python; the polarity check catches that one is negative. This catches the
    cases where both are grammatically positive but lexically opposed.
    """
    left_tokens = set(normalize(left).split())
    right_tokens = set(normalize(right).split())
    for pair in _ANTONYMS:
        if (left_tokens & pair) and (right_tokens & pair):
            if (left_tokens & pair) != (right_tokens & pair):
                return True
    return False


def shares_subject(left: str, right: str, *, minimum_overlap: float = 0.34) -> bool:
    """Are the two statements about the same thing?

    Compared over content words, so "likes Python" and "dislikes Python" share
    a subject while "likes Python" and "enjoys hiking" do not. A contradiction
    is only meaningful between statements about the same subject.
    """
    left_tokens = content_tokens(left)
    right_tokens = content_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    overlap = len(left_tokens & right_tokens) / min(len(left_tokens), len(right_tokens))
    return overlap >= minimum_overlap


def contradicts(left: str, right: str) -> bool:
    """Do these two statements assert opposite things about the same subject?

    Requires a shared subject. Without that, "user does not drink coffee" and
    "user likes Python" would count as a contradiction merely because one is
    negative.
    """
    if not shares_subject(left, right):
        return False
    if has_opposed_terms(left, right):
        return True
    return polarity(left) is not polarity(right)


# Words that are capitalised for reasons other than naming something.
#
# Kept deliberately short. Articles are not listed: only capitalised words are
# collected in the first place, so a lowercase "a" is never a candidate — while
# the "A" in "Project A" is precisely the part that distinguishes it from
# "Project B", and must not be discarded as an article.
_NOT_PROPER_NOUNS = frozenset({"user", "i", "im"})

# Interior dots and pluses are kept so "node.js" and "C++" survive intact;
# a trailing one is sentence punctuation and is trimmed below.
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9+#.]*")


def distinguishing_terms(text: str) -> set[str]:
    """Proper nouns and technical identifiers that pin a statement to a thing.

    "Project A" and "Project B" are different projects; "FastAPI" and "Django"
    are different frameworks. Content-word overlap cannot see the difference —
    both reduce to roughly the same tokens — but capitalisation and digits
    survive, and they are exactly what distinguishes one specific thing from
    another.

    The first word of the text is skipped: it is capitalised because it starts
    a sentence, not because it names something.
    """
    words = [word.rstrip(".") for word in _WORD.findall(text.strip())]
    terms: set[str] = set()
    for index, word in enumerate(words):
        if not word:
            continue
        if index == 0 and not word.islower() and not word.isupper():
            # Sentence-initial capital carries no information.
            continue
        if word.casefold() in _NOT_PROPER_NOUNS:
            continue
        if word[0].isupper() or any(char.isdigit() for char in word):
            terms.add(word.casefold())
    return terms


def has_conflicting_specifics(left: str, right: str) -> bool:
    """Do the two statements name different specific things?

    A conflict requires *each* side to name something the other does not.
    Sharing a term is not enough to clear the pair: "Project A" and
    "Project B" share "project", and the whole difference is in the part they
    do not share.

    One-sided extra terms are elaboration rather than disagreement
    ("uses Python" / "uses Python and Rust"), so both differences must be
    present before the pair is called distinct.
    """
    left_terms = distinguishing_terms(left)
    right_terms = distinguishing_terms(right)
    if not left_terms or not right_terms:
        return False
    return bool(left_terms - right_terms) and bool(right_terms - left_terms)


class MergeVerdict(str, Enum):
    """What may be done with a semantically similar pair."""

    merge = "merge"                # safe to treat as the same fact
    conflict = "conflict"          # opposite claims about one subject
    distinct = "distinct"          # related, but genuinely different facts


@dataclass(frozen=True, slots=True)
class MergeDecision:
    verdict: MergeVerdict
    reason: str

    @property
    def is_merge(self) -> bool:
        return self.verdict is MergeVerdict.merge


def may_merge(existing: str, incoming: str) -> MergeDecision:
    """Decide whether two similar statements are the same fact.

    Called only after something else has already proposed the pair — a high
    similarity score, or a lexical match. Each layer of the decision handles
    what it is actually good at, because none of them is sufficient alone:

    * The **similarity threshold** that proposed the pair separates near
      paraphrases from merely related statements. Two different preferences
      ("practical examples" / "short answers") score well below a true
      restatement and never reach this function.
    * The **contradiction check** catches what similarity provably cannot:
      opposite claims score *higher* than genuine duplicates.
    * The **specifics check** catches different named things, which content
      words alone reduce to the same tokens.
    * The **caller's category scoping** keeps different kinds of fact apart,
      so "is learning Python" is never compared against "prefers Python".

    Anything that survives all four is a restatement of one fact.
    """
    if normalize(existing) == normalize(incoming):
        return MergeDecision(MergeVerdict.merge, "identical after normalisation")

    if contradicts(existing, incoming):
        # The single most important rule in this module.
        return MergeDecision(
            MergeVerdict.conflict,
            "opposite claims about the same subject",
        )

    if has_conflicting_specifics(existing, incoming):
        return MergeDecision(MergeVerdict.distinct, "names different specific things")

    return MergeDecision(MergeVerdict.merge, "restatement of the same fact")
