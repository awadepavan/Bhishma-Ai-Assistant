"""Tokenising a query and a chunk so they can be compared.

Why this is not `app/memory/normalization.py`
---------------------------------------------
That module is right for what it does and wrong for this. Two of its choices
are actively harmful here:

* It strips every punctuation mark. `Next.js`, `C++`, `C#`,
  `gemini-embedding-001` and `/api/v1/chat/stream` all survive as a handful of
  disconnected fragments, and the exact match a technical query depends on
  becomes impossible. Retrieval needs the punctuation that memory
  deduplication is right to discard.

* Its stopword list drops *learning, learn, prefers, use, uses, work, project*.
  For deciding whether two stored facts are the same, those words are noise.
  For searching a knowledge base whose folders are literally `learning/`,
  `preferences/` and `projects/`, they are the question. "How do I prefer to
  learn?" would normalise to nothing at all.

So this module keeps two views of every text and uses each for what it is good
at: a **word** view for overlap and paraphrase-tolerant matching, and a
**symbol** view that preserves identifiers exactly. Everything is local,
deterministic and free.
"""

from __future__ import annotations

import re
import unicodedata

# One symbol: starts and ends on an alphanumeric (or `+`/`#`/`_`, so `C++`,
# `C#` and a trailing underscore survive), and may carry `. / - _ + #` inside.
#
# Anchoring the end this way is what makes a sentence-final full stop fall off
# `Next.js.` while the interior dot of `Next.js` stays. The single-character
# alternative catches `5`, `C` and the like.
_SYMBOL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+#./-]*[A-Za-z0-9_+#]|[A-Za-z0-9]")

# Splits a symbol into its plain-word parts: `gemini-embedding-001` also
# contributes `gemini`, `embedding` and `001`, so a query naming only part of
# an identifier still matches.
_PARTS = re.compile(r"[^a-z0-9]+")

# Deliberately tiny — roughly a tenth of the memory list. Only words that
# genuinely cannot distinguish one document from another are here.
#
# Nothing about learning, preferring, using, building, working or projects is
# in this list, because those are the subjects of this knowledge base rather
# than filler in it. Removing them would be removing the query.
STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "am", "do", "does", "did", "to", "of", "in", "on", "at", "for",
        "with", "and", "or", "as", "by", "from", "that", "this", "these",
        "those", "it", "its", "i", "im", "my", "me", "mine", "you", "your",
        "we", "our", "what", "which", "who", "whom", "whose", "when", "where",
        "how", "why", "can", "could", "should", "would", "will", "shall",
        "may", "might", "must", "about", "there", "here", "any", "some",
        "all", "into", "over", "than", "then", "so", "if", "but", "not",
        "have", "has", "had", "get", "gets", "got", "tell", "know", "please",
    }
)

# A word shorter than this carries almost no signal on its own — except when
# it is an identifier, which is checked separately and never length-filtered.
MIN_WORD_LENGTH = 2


def fold(text: str) -> str:
    """Casefold and strip accents, changing nothing else.

    Punctuation survives, which is the entire point. `Next.js` becomes
    `next.js`, not `next js`.
    """
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.casefold()


def symbols(text: str) -> list[str]:
    """Every symbol in the text, folded, in order.

    Order is kept because phrase matching needs it. Callers that only care
    about membership take the set.
    """
    return [match.group(0).casefold() for match in _SYMBOL.finditer(fold(text))]


def words(text: str) -> list[str]:
    """Plain word tokens, in order, with stopwords removed.

    A compound symbol contributes both itself and its parts, so a query for
    `embeddings` matches a chunk mentioning `knowledge_embeddings` while a
    query for the whole identifier still matches exactly.
    """
    tokens: list[str] = []
    for symbol in symbols(text):
        for token in _expand(symbol):
            if token in STOPWORDS:
                continue
            if len(token) < MIN_WORD_LENGTH and not token.isdigit():
                continue
            tokens.append(token)
    return tokens


def word_set(text: str) -> set[str]:
    return set(words(text))


def _expand(symbol: str) -> list[str]:
    """A symbol plus its parts, without duplicates and in order."""
    found = [symbol]
    for part in _PARTS.split(symbol):
        if part and part != symbol:
            found.append(part)
    return found


def is_identifier(symbol: str, original: str | None = None) -> bool:
    """Whether a symbol is a name a query could match *exactly*.

    Three things qualify, and each corresponds to something a person types
    when they mean one specific thing:

    * a digit anywhere — `35658`, `v1`, `gemini-embedding-001`
    * an interior separator — `next.js`, `api/v1/chat/stream`,
      `knowledge_embeddings`, `c++`
    * internal capitalisation in the source text — `FastAPI`, `PostgreSQL`

    An ordinary lowercase word is not an identifier. Treating one as such
    would give "the" and "project" the same exact-match weight as a property
    ID, which is exactly the boost's failure mode.
    """
    if len(symbol) < 2:
        # A lone digit or letter is not a name. Without this, "2 + 2" would
        # claim an exact-identifier match against every chunk containing a 2.
        return False
    if any(char.isdigit() for char in symbol):
        return True
    if any(char in "._/-+#" for char in symbol):
        return True
    if original is not None and len(original) > 1:
        # CamelCase or an acronym: a capital anywhere but the first position,
        # or the whole word upper case.
        if original.isupper() or any(char.isupper() for char in original[1:]):
            return True
    return False


def identifiers(text: str) -> set[str]:
    """Technical names in the text, folded, for exact comparison.

    Matched against the query verbatim rather than by overlap: half of
    `gemini-embedding-001` is not a weaker match for it, it is a different
    thing.
    """
    if not text:
        return set()
    found: set[str] = set()
    for match in _SYMBOL.finditer(text):
        raw = match.group(0)
        folded = raw.casefold()
        if is_identifier(folded, raw):
            found.add(folded)
            # The parts too, so `fastapi` in a heading matches a query for
            # `FastAPI` even when only one side is CamelCase.
            for part in _PARTS.split(folded):
                if part and part != folded and is_identifier(part, None):
                    found.add(part)
    return found


def coverage(query_tokens: set[str], field_tokens: set[str]) -> float:
    """Share of the query's tokens that appear in this field, 0.0-1.0.

    Coverage of the *query* rather than Jaccard: a long chunk should not be
    penalised for containing more than the question asked about. What matters
    is how much of what was asked, this text answers.
    """
    if not query_tokens or not field_tokens:
        return 0.0
    return len(query_tokens & field_tokens) / len(query_tokens)


def contains_phrase(query_words: list[str], field_words: list[str]) -> bool:
    """Whether the query's words appear contiguously in the field.

    "learning style" should favour `preferences/learning-style.md` over a
    chunk that happens to say "learning" in one paragraph and "style" in
    another. Deliberately a plain sublist scan: at these lengths anything
    cleverer would cost more to read than it saves to run.
    """
    if len(query_words) < 2 or len(field_words) < len(query_words):
        return False
    first = query_words[0]
    span = len(query_words)
    for index, token in enumerate(field_words):
        if token == first and field_words[index : index + span] == query_words:
            return True
    return False


def longest_phrase_hit(query_words: list[str], field_words: list[str]) -> int:
    """Length of the longest contiguous run of query words in the field.

    Returns 0 or 1 for "no real phrase", so a caller can scale a bonus by how
    much of the question was matched as a unit rather than treating a
    two-word and a five-word phrase alike.
    """
    if not query_words or not field_words:
        return 0
    best = 0
    for start in range(len(query_words)):
        for end in range(len(query_words), start + best, -1):
            if contains_phrase(query_words[start:end], field_words):
                best = max(best, end - start)
                break
    return best
