"""What a message says about itself, read from its text alone.

Pure and deterministic: no database, no provider, no randomness. Everything
the router knows about the *stores* comes from `vocabulary`; everything it
knows about the *message* comes from here.

Every rule below exists because a naive version gets a real message wrong,
and the comments say which one. Keywords are a starting point, never the
whole rule: "binary search" is not a web search, "tell me" is not about the
user, and "how do I bake bread?" is not a question about who they are.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.capabilities.models import ToolGroup
from app.knowledge.text import fold, identifiers, words

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'"})


def normalise(message: str) -> str:
    """Casefolded, accent-stripped, straight apostrophes, single spaces."""
    return " ".join(fold((message or "").translate(_APOSTROPHES)).split())


def stem(token: str) -> str:
    """A deliberately crude suffix strip, applied identically to both sides.

    Routing compares "projects" in a question with "project" in a heading, and
    "working" with "work". Precision does not matter here — the same function
    runs on the message and on the stores, so any error cancels out.
    """
    if token.isdigit() or len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        return token[:-3]
    if token.endswith("ed") and len(token) > 5:
        return token[:-2]
    if token.endswith(("ches", "shes", "sses", "xes", "zes")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def stemmed_words(text: str) -> set[str]:
    return {stem(token) for token in words(text)}


# Words that say how to answer rather than what the question is about. They
# would otherwise inflate how much a question appears to overlap a store.
GENERIC_WORDS = frozenset(
    stem(word)
    for word in (
        "tell", "explain", "show", "give", "describe", "summarise", "summarize",
        "want", "need", "like", "thing", "things", "something", "anything",
        "everything", "way", "best", "good", "new", "please", "help", "based",
        "find", "suggest", "useful", "kind", "sort", "type", "also", "just",
        "really", "now", "current", "currently", "today", "right", "ever",
        "much", "many", "more", "most", "lot", "use", "overview", "myself",
        "mine", "brief", "short", "detail", "details", "again",
    )
)

# --- first person ------------------------------------------------------------

_POSSESSIVE = re.compile(r"\b(?:my|mine|myself)\b")
_CONTRACTION = re.compile(r"\bi'(?:m|ve|d|ll)\b")
_ABOUT_ME = re.compile(r"\b(?:about|of|for|regarding)\s+me\b")
_VERB_ME = re.compile(r"\b([a-z]+)\s+me\b")
_TOKENS = re.compile(r"[a-z']+")

# "Tell me about recursion" is a request addressed to Bhishma, not a question
# about the user. "Teach me" and "suit me" are different: the answer depends
# on who they are.
_GENERIC_ME_VERBS = frozenset(
    {
        "tell", "show", "give", "let", "help", "remind", "explain", "send",
        "ask", "call", "email", "text", "get", "find", "to", "with", "from",
        "at", "on", "by", "and", "or", "excuse", "pardon", "allow", "walk",
        "guide", "take", "bring", "make",
        # Verbs that produce something *for* a recipient. "Write me a story"
        # names who receives the story, not who the story is about — and
        # reading it as first person made it strong enough evidence to
        # overturn the creative-request refusal, which is how a dragon story
        # got through.
        "write", "draw", "create", "generate", "compose", "sing", "play",
    }
)

_MODALS = frozenset({"can", "could", "should", "shall", "may", "might", "must", "would"})

# "How do I bake bread?" is a how-to. "How do I prefer to learn?" is about the
# user. The verb after the pronoun is what separates them.
_HOWTO_PERSONAL_VERBS = frozenset(
    {
        "prefer", "like", "love", "enjoy", "hate", "dislike", "usually",
        "normally", "typically", "tend", "feel", "generally", "always", "often",
    }
)


def _mentions_self_as_subject(text: str) -> bool:
    tokens = _TOKENS.findall(text)
    for index, token in enumerate(tokens):
        if token != "i":
            continue
        previous = tokens[index - 1] if index > 0 else ""
        before = tokens[index - 2] if index > 1 else ""
        following = tokens[index + 1] if index + 1 < len(tokens) else ""
        if previous in _MODALS or (previous in {"do", "does"} and before == "how"):
            # Advice or how-to phrasing — unless the verb is about habit or taste.
            if following in _HOWTO_PERSONAL_VERBS:
                return True
            continue
        return True
    return False


def _mentions_self_as_object(text: str) -> bool:
    if _ABOUT_ME.search(text):
        return True
    return any(match.group(1) not in _GENERIC_ME_VERBS for match in _VERB_ME.finditer(text))


# --- third person ------------------------------------------------------------
#
# Bhishma is not only used by Pavan. Other people use it to find out about him,
# and they do not write "my" or "I" — they write "he", "his", or his name. A
# router that only recognises first person sends every one of those questions to
# the model with no retrieval at all, which is exactly what happened to "can you
# tell me about his first internship".
#
# Only masculine singular pronouns, because that is how the knowledge base
# refers to its subject throughout. "They" is deliberately excluded: it is far
# more often plural or generic ("how do they handle this?") than a reference to
# Pavan, and a false positive here sends an unrelated question to retrieval.
_THIRD_PERSON = re.compile(r"\b(?:he|him|his|himself)\b")


def is_third_person(text: str) -> bool:
    """Whether the message asks about Bhishma's subject in the third person."""
    return bool(_THIRD_PERSON.search(text))


def is_first_person(text: str) -> bool:
    """Whether the message is about the person asking.

    Plural first person is deliberately excluded. "What auth strategy are we
    using?" and "Where were we?" are about *this conversation*, whose summary
    and recent messages are always in context — searching long-term memory
    or documents for them would spend a request on something already present.
    """
    return bool(
        _POSSESSIVE.search(text)
        or _CONTRACTION.search(text)
        or _mentions_self_as_subject(text)
        or _mentions_self_as_object(text)
    )


# --- memory cues -------------------------------------------------------------

_RECALL = re.compile(
    r"\b(?:remember(?:ed)?|recall|told you|i told|i said|i mentioned|i asked|"
    r"i shared|asked you|mentioned|you know about me|you know of me|saved|"
    r"stored|noted|earlier|previously|last time|yesterday|the other day|"
    r"last week)\b"
)
_CORRECTION = re.compile(
    r"\b(?:actually|no longer|not anymore|any ?more|that's wrong|that is wrong|"
    r"that's not right|i meant|correction)\b"
)
_STATEMENT_START = re.compile(
    r"^(?:(?:actually|also|btw|by the way|oh|so|well|and|but|now|ok|okay)[, ]+)*"
    r"(?:i\b|i'|my\b)"
)
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")

_DOC_CUE_WORDS = frozenset(
    stem(word)
    for word in (
        "document", "documents", "documentation", "docs", "doc", "notes",
        "note", "file", "files", "readme", "portfolio", "resume", "cv",
        "wrote", "written",
    )
)


def is_personal_statement(text: str) -> bool:
    """A sentence that tells Bhishma something, rather than asks.

    Checked per sentence, so "I prefer short answers. What is recursion?"
    still counts: its first sentence is durable personal information the
    memory tools must be available to store.
    """
    for match in _SENTENCE.finditer(text):
        sentence = match.group(0).strip()
        if not sentence or sentence.endswith("?"):
            continue
        if _STATEMENT_START.match(sentence):
            return True
    return False


# --- tool intents ------------------------------------------------------------

_WEATHER_STRONG = re.compile(r"\b(?:weather|forecast)\b")
_WEATHER_WEAK = re.compile(
    r"\b(?:temperature|humidity|humid|rain|raining|rainy|snow|snowing|windy|"
    r"sunny|hot|cold|warm)\b"
)
_WEATHER_CONTEXT = re.compile(
    r"\b(?:now|today|tonight|tomorrow|currently|current|outside|this (?:week|weekend))\b"
)
# A capitalised place in the original text: "hot in Lisbon", but not
# "the temperature parameter in LLMs".
_PLACE = re.compile(r"\b(?:in|at|for)\s+[A-Z][a-z]+")

_CLOCK = re.compile(
    r"\bwhat time\b|\bcurrent time\b|\blocal time\b|\btime (?:right )?now\b|"
    r"\bwhat(?:'s| is)? (?:the |today's )?date\b|\btoday's date\b|"
    r"\bwhat day is (?:it|today)\b|\btime ?zone\b"
)

_WEB_EXPLICIT = re.compile(
    r"^(?:please\s+|can you\s+|could you\s+)?(?:search|google|look up|browse)\b|"
    r"\bsearch (?:for|the web|online|the internet)\b|\blook up\b|\bgoogle\b|"
    r"\bon the (?:web|internet)\b|\bonline\b|\bweb search\b|"
    r"\bfind (?:the )?(?:latest|current|recent)\b"
)
_NEWS = re.compile(r"\b(?:news|headlines|breaking)\b")
# Two strengths. A strong cue asks about the world even inside a personal
# message: "what do you remember about my project, and what is the latest
# FastAPI release?" needs a search for its second half. A weak cue in a
# personal message is usually about the user: "what have I done recently?".
# Possessives exclude both: "my latest project" is the user's, not the web's.
_STRONG_TIME = re.compile(
    r"(?<!my )(?<!our )(?<!your )(?<!his )\b(?:latest|up[- ]to[- ]date)\b|"
    r"\b(?:price of|stock price|exchange rate|live score)\b"
)
_WEAK_TIME = re.compile(
    r"\b(?:today's|tonight|right now|this week|this month|recent|recently|"
    r"nowadays|at the moment)\b|(?<!my )(?<!our )(?<!your )(?<!his )\bcurrent\b"
)

_ACTION = re.compile(
    r"^(?:please\s+|can you\s+|could you\s+)?(?:book|reserve|cancel|send|email|"
    r"schedule|order|buy|purchase|pay)\b|"
    r"\b(?:availability|available (?:rooms?|dates|villas?)|reservation|"
    r"book (?:a|the|me))\b"
)

_DATE = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
_ARITHMETIC = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*([-+*/×÷^])\s*(?=\(?\s*\d)"
)
_CALCULATION_WORDS = re.compile(
    r"\b(?:calculate|calculation|compute|evaluate|percent|percentage|gst|vat|"
    r"tax|interest|emi|discount|convert|sqrt|square root)\b"
)


def calculation_intent(text: str) -> bool:
    """Arithmetic worth a tool, but not "What is 2 + 2?".

    A calculator costs a tool round trip. It earns one when the arithmetic is
    something a language model reliably gets wrong: several operations,
    multi-digit operands, decimals or percentages. A single-digit sum is
    answered directly, which is also what the user asked for.
    """
    if not any(char.isdigit() for char in text):
        return False
    stripped = _DATE.sub(" ", text)
    if _CALCULATION_WORDS.search(stripped) or re.search(r"\d\s*%", stripped):
        return True
    operations = _ARITHMETIC.findall(stripped)
    if not operations:
        return False
    if len(operations) >= 2:
        return True
    operand = operations[0][0].replace(",", "")
    following = re.findall(r"[-+*/×÷^]\s*(\d[\d,]*(?:\.\d+)?)", stripped)
    numbers = [operand, *(value.replace(",", "") for value in following)]
    return any(len(number.split(".")[0]) >= 3 or "." in number for number in numbers)


def tool_intents(
    text: str, *, first_person: bool, original: str = "", about_user: bool | None = None
) -> tuple[set[ToolGroup], list[str]]:
    """Which tool families the message needs, with a reason code for each.

    `text` is the normalised message; `original` keeps its capitalisation,
    which is the only cheap signal that "in Tokyo" names a place.

    `about_user` suppresses the weak time-sensitive cue in the same way first
    person does: "what is he working on recently?" is a question about Pavan,
    not a request to search the web. It defaults to `first_person` so existing
    callers behave exactly as before.
    """
    if about_user is None:
        about_user = first_person
    groups: set[ToolGroup] = set()
    reasons: list[str] = []

    if _WEATHER_STRONG.search(text) or (
        _WEATHER_WEAK.search(text)
        and (_WEATHER_CONTEXT.search(text) or _PLACE.search(original))
    ):
        groups.add(ToolGroup.weather)
        reasons.append("weather_intent")

    if _CLOCK.search(text):
        groups.add(ToolGroup.clock)
        reasons.append("clock_intent")

    if calculation_intent(text):
        groups.add(ToolGroup.calculator)
        reasons.append("calculation_intent")

    action = bool(_ACTION.search(text))
    if action:
        groups.add(ToolGroup.actions)
        reasons.append("action_intent")

    if _WEB_EXPLICIT.search(text) or _NEWS.search(text):
        groups.add(ToolGroup.web_search)
        reasons.append("web_search_intent")
    elif not groups and (
        # "Right now" in a weather or time question belongs to that tool, and
        # "current availability" to the action — hence `not groups`.
        _STRONG_TIME.search(text)
        or (_WEAK_TIME.search(text) and not about_user)
    ):
        groups.add(ToolGroup.web_search)
        reasons.append("time_sensitive")

    return groups, reasons


# --- the signal bundle -------------------------------------------------------


@dataclass(frozen=True)
class MessageSignals:
    """Everything routing reads from the message text. No content is kept
    beyond normalised tokens, and nothing here is logged."""

    text: str
    tokens: frozenset[str] = frozenset()
    identifiers: frozenset[str] = frozenset()
    first_person: bool = False
    # The same question asked by somebody else: "where did he intern?".
    third_person: bool = False
    broad_personal: bool = False
    personal_statement: bool = False
    recall_cue: bool = False
    correction_cue: bool = False
    doc_cue: bool = False
    tool_groups: frozenset[ToolGroup] = frozenset()
    reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def about_user(self) -> bool:
        """Whether the message is about Bhishma's subject, however phrased.

        This, not `first_person`, is what retrieval should key on. Bhishma is
        used both by Pavan and by other people asking about him, and the two
        groups never phrase a question the same way.
        """
        return self.first_person or self.third_person

    @property
    def memory_cue(self) -> bool:
        return self.recall_cue or self.personal_statement or self.correction_cue


def extract_signals(message: str) -> MessageSignals:
    text = normalise(message)
    all_tokens = stemmed_words(text)
    content = frozenset(all_tokens - GENERIC_WORDS)
    first_person = is_first_person(text)
    third_person = is_third_person(text)
    about_user = first_person or third_person
    groups, reasons = tool_intents(
        text, first_person=first_person, original=message or "", about_user=about_user
    )

    return MessageSignals(
        text=text,
        tokens=content,
        identifiers=frozenset(identifiers(message or "")),
        first_person=first_person,
        third_person=third_person,
        # "What do you know about me?" and "what do you know about him?" — about
        # the user, with nothing specific to match on, so they concern every
        # store equally.
        broad_personal=about_user and not content and not groups,
        # Deliberately first person only. A statement is something the subject
        # says about themselves; a visitor asserting a fact about Pavan is not
        # grounds to store one.
        personal_statement=first_person and is_personal_statement(text),
        recall_cue=bool(_RECALL.search(text)),
        correction_cue=bool(_CORRECTION.search(text)),
        doc_cue=bool(all_tokens & _DOC_CUE_WORDS),
        tool_groups=frozenset(groups),
        reasons=tuple(reasons),
    )
