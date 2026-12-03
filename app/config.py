"""Application configuration, loaded from environment variables / .env.

Secrets live only here and only in memory. Nothing in this module is ever
persisted to the database (see the privacy requirements in the project spec).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["gemini", "openai", "custom"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Provider selection -------------------------------------------------
    llm_provider: ProviderName = "gemini"

    # Gemini
    gemini_api_key: SecretStr | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    # Default is a "lite" model deliberately: it has no hidden reasoning-token
    # overhead and a far larger free-tier daily quota than the flagship models.
    gemini_model: str = "gemini-3.5-flash-lite"
    # Background memory extraction runs on its own (cheaper) model so it never
    # competes with chat for the flagship model's quota.
    gemini_extraction_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"

    # OpenAI
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    openai_model: str = "gpt-4o-mini"

    # Any other OpenAI-compatible endpoint
    custom_api_key: SecretStr | None = None
    custom_base_url: str | None = None
    custom_model: str | None = None

    # --- Application --------------------------------------------------------
    database_url: str = "sqlite+aiosqlite:///./data/bhishma.db"
    log_level: str = "INFO"
    request_timeout_seconds: float = 60.0
    max_retries: int = 3

    # Agents SDK tracing uploads to OpenAI and needs an OpenAI key; off by default.
    enable_tracing: bool = False

    # --- Memory tuning ------------------------------------------------------
    memory_retrieval_limit: int = Field(default=5, ge=1, le=50)

    # --- Semantic memory ----------------------------------------------------
    # "provider" uses the configured LLM provider's embedding endpoint;
    # "none" disables semantic memory entirely and falls back to lexical
    # retrieval; "fake" is a deterministic offline provider used by tests.
    embedding_provider: str = "provider"
    # Empty means "whatever the active provider's default embedding model is".
    embedding_model: str | None = None
    # 768 rather than the model's native 3072: Gemini supports Matryoshka
    # truncation, and 768 keeps a stored vector at 3 KB instead of 12 KB with
    # no measurable loss at this scale. Truncated vectors are re-normalised.
    embedding_dimensions: int = Field(default=768, ge=32, le=4096)
    # Batched so a backfill of 200 memories is a handful of requests, not 200.
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    # After a quota error, stop trying for this long rather than re-failing on
    # every query. Retrieval falls back to lexical meanwhile.
    embedding_cooldown_seconds: float = Field(default=300.0, ge=0.0)

    # hybrid | lexical | semantic. Hybrid degrades to lexical on its own if
    # embeddings are unavailable; this setting is about intent, not health.
    memory_retrieval_mode: str = "hybrid"

    # --- Conversation intelligence -----------------------------------------
    # "provider" summarises with the configured LLM provider; "fake" is the
    # deterministic offline summariser; "none" disables summarisation, leaving
    # the recent-window behaviour of Phase 3-8 exactly as it was.
    summary_provider: str = "provider"
    # Empty means "the same model chat uses". Summarisation is extraction, not
    # writing, so a cheaper model is usually the right answer — but that is a
    # deployment decision, not something to hardcode.
    summary_model: str | None = None

    # Start summarising when the *unsummarised* part of a conversation passes
    # this many estimated tokens. Set below max_history_tokens on purpose: the
    # point is to have a summary ready before the window starts dropping
    # material, not to react once something has already been lost.
    summary_trigger_tokens: int = Field(default=4500, ge=256)
    # Never compress the newest turns. They carry the pronouns and references
    # a summary cannot preserve, and the model needs them verbatim.
    summary_keep_recent_messages: int = Field(default=20, ge=4)
    # A summary that may grow at every checkpoint is not a summary. This bounds
    # what the rendered block is allowed to cost.
    summary_max_tokens: int = Field(default=900, ge=128)
    # Conversation-local facts are precise and cheap, but not free; past this
    # many the least important unpinned ones are retired.
    max_conversation_facts: int = Field(default=40, ge=4)

    # The ceiling on everything sent to the model in one turn. Not the model's
    # real context length: the safe budget we choose to stay inside, so an
    # oversized request is refused locally rather than by the provider.
    max_model_context_estimate: int = Field(default=12000, ge=1024)

    # --- Knowledge base ------------------------------------------------------
    # Static documents the *user* wrote and supplied, as opposed to memories
    # Bhishma distilled. A relative path is resolved against the working
    # directory, matching how DATABASE_URL already behaves.
    #
    # Note this currently points at the same folder that holds bhishma.db. The
    # loader only reads supported document extensions, so the database and its
    # write-ahead log are never candidates — but that is a property worth
    # knowing rather than assuming, and it is tested.
    knowledge_dir: Path = Field(
        default=Path("./data"),
        validation_alias=AliasChoices(
            "KNOWLEDGE_DATA_DIR", "KNOWLEDGE_DIR", "knowledge_dir"
        ),
    )

    # --- Knowledge chunking --------------------------------------------------
    # A chunk is the unit that will later be embedded and retrieved, so these
    # bound how much text one retrieval slot can carry. Sized against Gemini's
    # embedding model and this project's retrieval limit rather than against
    # the current documents, which are small enough never to reach them.
    #
    # Target is what a well-structured section should cost; max is the hard
    # ceiling past which a section is split. Overlap applies only to split
    # chunks, never between ordinary sections.
    knowledge_chunk_target_tokens: int = Field(default=400, ge=64, le=4000)
    knowledge_chunk_max_tokens: int = Field(default=800, ge=128, le=8000)
    knowledge_chunk_overlap_tokens: int = Field(default=80, ge=0, le=1000)
    # Below this, a section body is too small to stand alone as a retrieval
    # result ("Yes." or "Important:") and is merged into an adjacent section.
    knowledge_chunk_min_tokens: int = Field(default=24, ge=0, le=500)

    # --- Knowledge retrieval -------------------------------------------------
    # How many chunks one search returns, and the ceiling a caller may ask
    # for. The default is small on purpose: retrieval feeds a context budget
    # later, and returning all 61 chunks would defeat the point of ranking.
    knowledge_search_limit: int = Field(default=5, ge=1, le=20)
    knowledge_search_max_limit: int = Field(default=20, ge=1, le=100)

    # Below this a chunk is noise for the query and is not returned at all.
    # Returning nothing is a better answer than returning something unrelated.
    knowledge_min_relevance: float = Field(default=0.15, ge=0.0, le=1.0)

    # ...and a separate, more important gate: the minimum *query-dependent*
    # signal a chunk needs before it may be returned at all.
    #
    # Two thresholds rather than one because they answer different questions.
    # The quality and depth signals contribute a baseline to every chunk
    # regardless of the query, which is already enough to clear the score
    # threshold above — so a fused score alone would make every chunk a
    # plausible answer to every question, including "how do I bake bread?".
    # Structural signals should decide the *order* of relevant chunks, never
    # whether an irrelevant one is relevant.
    knowledge_min_query_signal: float = Field(default=0.08, ge=0.0, le=1.0)

    # --- Knowledge in chat ---------------------------------------------------
    # Whether a normal chat turn consults the knowledge base at all. On by
    # default; the switch exists so a turn can be reproduced without it when
    # diagnosing a ranking, not because clients should ever send a flag.
    knowledge_retrieval_enabled: bool = True

    # "hybrid" or "lexical". Forcing lexical is how the quota-exhausted path
    # gets exercised against the real index without touching the frontend: it
    # makes zero embedding requests and still retrieves.
    knowledge_retrieval_mode: str = "hybrid"

    # How many ranked chunks a turn asks for before the token budget decides
    # how many actually fit. Larger than the number that will be injected, so
    # a run of long passages does not leave the budget half spent.
    knowledge_context_candidates: int = Field(default=8, ge=1, le=20)

    # The hybrid ranking weights. Semantic carries the most because meaning is
    # what lexical matching gets wrong, but it does not dominate: it is the
    # signal most prone to confident nonsense, and it cannot tell one
    # identifier from another.
    #
    # They do not have to sum to 1.0 — the score is normalised by their total,
    # so raising one lowers the others' influence without anyone having to
    # rebalance the set by hand.
    knowledge_weight_semantic: float = Field(default=0.55, ge=0.0, le=1.0)
    knowledge_weight_lexical: float = Field(default=0.30, ge=0.0, le=1.0)
    knowledge_weight_metadata: float = Field(default=0.15, ge=0.0, le=1.0)

    # --- Scope guard ---------------------------------------------------------
    # Bhishma answers for one person. A request with nothing to do with them —
    # football scores, a dragon story, the capital of France — is declined
    # before any retrieval, tool call or chat request happens.
    #
    # Deliberately narrow: a general technical question is usually the user's
    # own learning, and wrongly refusing a follow-up is far more costly than
    # answering one extra question. Off restores unconditional answering.
    scope_guard_enabled: bool = True
    # Recent messages that establish conversation context for scope, so
    # "What is BaseModel?" stays in scope after "I'm studying Pydantic".
    scope_history_messages: int = Field(default=6, ge=0, le=40)

    # --- Capability routing --------------------------------------------------
    # Decide per turn whether memory, knowledge and tools are needed, rather
    # than retrieving memory and knowledge on every message. Off restores the
    # previous always-retrieve behaviour exactly; it exists as a kill switch
    # for diagnosing a routing decision, not as a mode clients choose.
    capability_routing_enabled: bool = True
    # Knowledge folders whose file names name the user's own things. A
    # question mentioning `orion` routes to documents when `projects/orion.md`
    # exists, while `learning/python.md` does not make "What is Python?"
    # personal.
    routing_entity_categories: list[str] = Field(default_factory=lambda: ["projects"])
    # Extra names the user goes by, as a JSON list: USER_ALIASES='["Kay"]'.
    # Names written as "Name: ..." in profile documents are found on their own.
    user_aliases: list[str] = Field(default_factory=list)

    # --- Tools ---------------------------------------------------------------
    # Calls to calculator, clock, weather and web search per turn. Separate
    # from the memory tool budget so a lookup never starves a memory write.
    max_external_tool_calls_per_turn: int = Field(default=3, ge=1, le=10)
    # Per call. A slow third-party service fails the call, never the turn.
    tool_timeout_seconds: float = Field(default=10.0, ge=1.0, le=60.0)
    calculator_tool_enabled: bool = True
    clock_tool_enabled: bool = True
    # Open-Meteo: free, no key. The place name asked about is sent to it.
    weather_tool_enabled: bool = True
    # Tavily. Unavailable, and reported as such, until TAVILY_API_KEY is set.
    web_search_tool_enabled: bool = True
    tavily_api_key: SecretStr | None = None

    # --- Orchestration limits ----------------------------------------------
    # Enough for a message carrying three distinct facts; low enough that a
    # search/search/search loop cannot burn the free-tier quota.
    max_memory_tool_calls_per_turn: int = Field(default=3, ge=1, le=10)
    # SDK-level loop guard: one model call + tool round trips.
    max_agent_turns: int = Field(default=6, ge=1, le=20)

    # --- Conversation context window ---------------------------------------
    # The database keeps every message; these bound only what is sent to the
    # model. Conservative defaults suited to a Flash-Lite-class context.
    max_history_messages: int = Field(default=40, ge=2)
    max_history_tokens: int = Field(default=6000, ge=256)

    # `.env.example` documents these as BHISHMA_*, which is the name a reader
    # will actually type. Without the alias, pydantic-settings would only bind
    # DEBUG_MODE / HOST / PORT and the documented variables would silently do
    # nothing — which is exactly what happened until a live run noticed the
    # debug flag was being ignored.
    debug_mode: bool = Field(
        default=False,
        validation_alias=AliasChoices("BHISHMA_DEBUG", "DEBUG_MODE", "debug_mode"),
    )

    # --- HTTP API -----------------------------------------------------------
    host: str = Field(
        default="127.0.0.1",
        validation_alias=AliasChoices("BHISHMA_HOST", "HOST", "host"),
    )
    port: int = Field(
        default=8000,
        validation_alias=AliasChoices("BHISHMA_PORT", "PORT", "port"),
    )
    # Explicit origins only; never "*" alongside credentials.
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    @model_validator(mode="after")
    def _require_active_provider_credentials(self) -> Settings:
        """Fail fast at startup rather than at the first API call."""
        missing: list[str] = []
        if self.llm_provider == "gemini" and not self.gemini_api_key:
            missing.append("GEMINI_API_KEY")
        elif self.llm_provider == "openai" and not self.openai_api_key:
            missing.append("OPENAI_API_KEY")
        elif self.llm_provider == "custom":
            if not self.custom_api_key:
                missing.append("CUSTOM_API_KEY")
            if not self.custom_base_url:
                missing.append("CUSTOM_BASE_URL")
            if not self.custom_model:
                missing.append("CUSTOM_MODEL")
        if missing:
            raise ValueError(
                f"Missing required setting(s) for LLM_PROVIDER="
                f"'{self.llm_provider}': {', '.join(missing)}. "
                "Copy .env.example to .env and fill it in."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Cached accessor so the .env file is parsed once per process."""
    return Settings()
