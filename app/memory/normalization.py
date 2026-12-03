"""Text normalisation and similarity, used for deduplication.

All of this is deterministic and local. Deciding that "User prefers Python"
and "user prefers python." are the same fact must never cost a Gemini request.
"""

from __future__ import annotations

import re
import unicodedata

_PUNCTUATION = re.compile(r"[^\w\s]")
_WHITESPACE = re.compile(r"\s+")

# Dropped before comparison: they carry no distinguishing meaning, and their
# presence or absence is exactly what makes near-identical facts look different.
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "to", "of", "in", "on", "at", "for", "with", "and", "or", "but",
        "that", "this", "these", "those", "it", "its", "as", "by", "from",
        "user", "i", "im", "my", "me", "mine", "myself", "you", "your",
        "currently", "now", "also", "really", "very", "quite", "just",
        "using", "use", "uses", "prefer", "prefers", "like", "likes",
        "learn", "learns", "learning", "working", "work", "works",
        "instead", "more", "than", "over", "when", "while", "about",
    }
)

# Words that signal the statement describes a *replacement* of a current state
# rather than an addition to a list.
_REPLACEMENT_MARKERS = frozenset(
    {"now", "instead", "no", "longer", "anymore", "switched", "moved", "changed", "new"}
)

# Words that signal the statement is additive.
_ADDITIVE_MARKERS = frozenset({"also", "another", "additionally", "too", "plus", "as well"})


def normalize(text: str) -> str:
    """Casefold, strip accents and punctuation, collapse whitespace.

    The result is what gets stored in `normalized_content` and compared for
    exact duplicates.
    """
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = ascii_text.casefold()
    without_punctuation = _PUNCTUATION.sub(" ", lowered)
    return _WHITESPACE.sub(" ", without_punctuation).strip()


def content_tokens(text: str) -> set[str]:
    """Meaningful words only, for similarity comparison."""
    return {
        token
        for token in normalize(text).split()
        if token not in _STOPWORDS and len(token) > 1
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def similarity(left: str, right: str) -> float:
    """Word-overlap similarity in 0.0-1.0.

    Blends two views of the text, because either alone is wrong:

    * Content words only ("practical examples") see through paraphrasing, but
      discard so much that "Project A" and "Project B" both reduce to
      {project} and look identical.
    * All words keep the distinguishing detail, but score genuine paraphrases
      low because filler words differ.

    Averaging the two keeps paraphrases together while holding near-identical
    phrasings with one crucial difference apart. Order is ignored throughout:
    it varies freely between restatements, the meaningful word set does not.
    """
    if normalize(left) == normalize(right):
        return 1.0

    content = _jaccard(content_tokens(left), content_tokens(right))
    full = _jaccard(set(normalize(left).split()), set(normalize(right).split()))
    return (content + full) / 2


def _containment(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def containment(left: str, right: str) -> float:
    """How much of the smaller fact is contained in the larger one.

    Catches "prefers Python" vs "prefers Python for backend work", which
    Jaccard scores low despite one clearly restating the other.

    Measured over content words *and* all words, taking the lower of the two.
    Content words alone are far too eager: "works on Project A" and "works on
    Project B" both reduce to {project} and score a perfect 1.0 despite being
    different projects. Requiring the full-text view to agree prevents that.
    """
    content = _containment(content_tokens(left), content_tokens(right))
    full = _containment(set(normalize(left).split()), set(normalize(right).split()))
    return min(content, full)


def suggests_replacement(text: str) -> bool:
    """Does this statement read as replacing a previous state?"""
    tokens = set(normalize(text).split())
    if tokens & _ADDITIVE_MARKERS:
        return False
    return bool(tokens & _REPLACEMENT_MARKERS)


def suggests_addition(text: str) -> bool:
    return bool(set(normalize(text).split()) & _ADDITIVE_MARKERS)


def shares_grounding(memory_content: str, user_message: str, *, minimum: int = 1) -> bool:
    """Is the memory actually grounded in what the user said?

    This is the guard against memory feedback loops: if Bhishma says "you
    probably prefer React" and then tries to store that, none of the
    distinguishing words came from the user, and the candidate is rejected.
    Deliberately lenient — one shared content word is enough — so ordinary
    paraphrasing still passes.
    """
    memory_words = {token for token in content_tokens(memory_content) if len(token) >= 4}
    if not memory_words:
        return True  # nothing distinctive to check
    message_words = {token for token in content_tokens(user_message) if len(token) >= 4}
    return len(memory_words & message_words) >= minimum
