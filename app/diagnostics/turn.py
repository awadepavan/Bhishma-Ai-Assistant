"""Per-turn diagnostics.

A plain typed object, deliberately not a metrics backend. It is enough for the
CLI's debug mode and for logs today, and it is the natural thing to serialise
if a metrics exporter is added later.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ToolInvocation:
    """One tool call. `arguments_summary` is redacted: it records shape and
    size, never the memory text itself."""

    name: str
    arguments_summary: str
    success: bool = True
    result_count: int = 0
    duration_ms: float = 0.0
    error: str | None = None
    # "memory" for the memory tools, otherwise the tool group.
    group: str = "memory"
    # ok | error | timeout | unavailable | budget_exhausted
    status: str = "ok"


@dataclass
class TurnDiagnostics:
    preloaded_memories: int = 0
    tool_calls: int = 0
    tool_calls_blocked: int = 0
    search_cache_hits: int = 0
    history_items_total: int = 0
    history_items_used: int = 0
    deterministic_command: str | None = None
    invocations: list[ToolInvocation] = field(default_factory=list)

    # Semantic retrieval, counts only. Vectors and similarity scores are never
    # recorded here: they would be meaningless to a reader and are large
    # enough to swamp a log line.
    retrieval_mode: str | None = None
    semantic_candidates: int = 0
    lexical_candidates: int = 0
    merged_candidates: int = 0
    retrieval_fell_back: bool = False
    query_embedding_calls: int = 0
    embedding_cache_hits: int = 0
    embedding_failures: int = 0

    # Conversation intelligence. State and counts: what was available, what
    # was used, and how big the result was. Never the summary text itself —
    # a diagnostic exists to explain a decision, not to reproduce its input.
    summary_used: bool = False
    summary_covered_through: int = 0
    conversation_facts_available: int = 0
    conversation_facts_used: int = 0
    summary_maintenance_triggered: bool = False
    summary_maintenance_succeeded: bool = False
    summary_maintenance_requests: int = 0
    estimated_context_tokens: int = 0

    # Knowledge retrieval. Paths and headings are the most specific thing
    # recorded — never a passage, because this object is logged and the
    # knowledge base is the user's private writing.
    knowledge_search_performed: bool = False
    knowledge_mode: str | None = None
    knowledge_candidates: int = 0
    knowledge_results: int = 0
    knowledge_chunks_injected: int = 0
    knowledge_tokens_injected: int = 0
    knowledge_query_embedding_requests: int = 0
    knowledge_semantic_available: bool = False
    knowledge_fallback_reason: str | None = None
    knowledge_skipped_reason: str | None = None
    knowledge_sources: list[str] = field(default_factory=list)

    # Scope. Whether the request was about the user at all, and the code that
    # decided it — never the words behind it.
    scope: str | None = None
    scope_reason: str | None = None
    scope_blocked: bool = False

    # Capability routing. Capability names and reason codes such as
    # `entity_mention` — never the words that triggered them.
    capabilities: list[str] = field(default_factory=list)
    routing_reasons: list[str] = field(default_factory=list)
    routing_applied: bool = False
    memory_skipped_reason: str | None = None
    tool_groups_offered: list[str] = field(default_factory=list)
    tools_unavailable: list[str] = field(default_factory=list)
    external_tool_calls: int = 0

    def record(self, invocation: ToolInvocation) -> None:
        self.tool_calls += 1
        self.invocations.append(invocation)

    def _routing_log_fields(self) -> list[str]:
        if self.scope_blocked:
            return [f"scope=out_of_scope({self.scope_reason})"]
        if not self.routing_applied:
            return []
        parts = ["capabilities=" + "+".join(self.capabilities)]
        if self.memory_skipped_reason:
            parts.append(f"memory_skipped={self.memory_skipped_reason}")
        if self.tool_groups_offered:
            parts.append("tools_offered=" + "+".join(self.tool_groups_offered))
        if self.tools_unavailable:
            parts.append("tools_unavailable=" + "+".join(self.tools_unavailable))
        if self.external_tool_calls:
            parts.append(f"external_tool_calls={self.external_tool_calls}")
        return parts

    def _routing_debug_lines(self) -> list[str]:
        """What routing decided, as the debug view prints it. Codes only."""
        if self.scope_blocked:
            return [
                f"[scope: OUT_OF_SCOPE ({self.scope_reason})]",
                "[nothing retrieved, no tools, no model request]",
            ]
        if not self.routing_applied:
            return []
        lines = [
            "[capabilities: " + " + ".join(name.upper() for name in self.capabilities) + "]"
        ]
        if self.routing_reasons:
            lines.append(f"[routing: {', '.join(self.routing_reasons)}]")
        if self.memory_skipped_reason:
            lines.append(f"[memory: skipped ({self.memory_skipped_reason})]")
        if self.tool_groups_offered:
            lines.append(f"[tools offered: {', '.join(self.tool_groups_offered)}]")
        external = [call for call in self.invocations if call.group != "memory"]
        if external:
            lines.append(
                "[tool results: "
                + ", ".join(f"{call.name} {call.status}" for call in external)
                + "]"
            )
        if self.tools_unavailable:
            lines.append(f"[tools unavailable: {', '.join(self.tools_unavailable)}]")
        return lines

    def as_log_fields(self) -> str:
        """One-line summary for logs. Contains counts only, never content."""
        parts = self._routing_log_fields() + [
            f"memories_injected={self.preloaded_memories}",
            f"tool_calls={self.tool_calls}",
            f"tool_calls_blocked={self.tool_calls_blocked}",
            f"cache_hits={self.search_cache_hits}",
            f"history={self.history_items_used}/{self.history_items_total}",
        ]
        if self.deterministic_command:
            parts.append(f"command={self.deterministic_command}")
        if self.summary_used:
            parts.append(f"summary_through={self.summary_covered_through}")
        if self.conversation_facts_used:
            parts.append(
                f"facts={self.conversation_facts_used}"
                f"/{self.conversation_facts_available}"
            )
        if self.summary_maintenance_triggered:
            parts.append(
                "summary_maintenance="
                + ("ok" if self.summary_maintenance_succeeded else "failed")
            )
        if self.estimated_context_tokens:
            parts.append(f"context_tokens~{self.estimated_context_tokens}")
        if self.retrieval_mode:
            parts.append(f"retrieval={self.retrieval_mode}")
            parts.append(
                f"candidates={self.semantic_candidates}s/{self.lexical_candidates}l"
                f"/{self.merged_candidates}m"
            )
        if self.query_embedding_calls or self.embedding_cache_hits:
            parts.append(
                f"embeddings={self.query_embedding_calls}"
                f"(+{self.embedding_cache_hits} cached)"
            )
        if self.embedding_failures:
            parts.append(f"embedding_failures={self.embedding_failures}")
        if self.knowledge_search_performed:
            parts.append(
                f"knowledge={self.knowledge_chunks_injected}"
                f"/{self.knowledge_results} ({self.knowledge_mode})"
            )
            if self.knowledge_tokens_injected:
                parts.append(f"knowledge_tokens={self.knowledge_tokens_injected}")
            if self.knowledge_fallback_reason:
                parts.append(f"knowledge_fallback={self.knowledge_fallback_reason}")
        elif self.knowledge_skipped_reason:
            parts.append(f"knowledge_skipped={self.knowledge_skipped_reason}")
        return " ".join(parts)

    def render_debug(self) -> str:
        """Human-readable block for `--debug`. Still no memory content."""
        lines = self._routing_debug_lines() + [
            f"[memories injected: {self.preloaded_memories}]",
            f"[history: {self.history_items_used}/{self.history_items_total} items used]",
        ]
        if self.summary_used:
            lines.append(f"[summary: through message {self.summary_covered_through}]")
        else:
            lines.append("[summary: none]")
        if self.conversation_facts_available:
            lines.append(
                f"[conversation facts: {self.conversation_facts_used}"
                f" of {self.conversation_facts_available}]"
            )
        if self.summary_maintenance_triggered:
            state = "updated" if self.summary_maintenance_succeeded else "failed"
            lines.append(f"[summary maintenance: {state} this turn]")
        if self.estimated_context_tokens:
            lines.append(f"[estimated context: {self.estimated_context_tokens:,} tokens]")
        if self.deterministic_command:
            lines.append(f"[deterministic command: {self.deterministic_command}]")
        if self.invocations:
            names = ", ".join(
                f"{call.name}({call.result_count})" if call.success else f"{call.name}!"
                for call in self.invocations
            )
            lines.append(f"[tool calls: {names}]")
        else:
            lines.append("[tool calls: none]")
        if self.knowledge_search_performed:
            lines.append(
                f"[knowledge: {self.knowledge_chunks_injected} of "
                f"{self.knowledge_results} chunks injected, "
                f"{self.knowledge_tokens_injected} tokens, "
                f"{self.knowledge_mode}]"
            )
            if self.knowledge_sources:
                # Source paths only. A path is what a person could open; the
                # passage itself stays out of the terminal.
                lines.append(f"[knowledge sources: {', '.join(self.knowledge_sources)}]")
            if self.knowledge_fallback_reason:
                lines.append(
                    f"[knowledge fell back to lexical: {self.knowledge_fallback_reason}]"
                )
        elif self.knowledge_skipped_reason:
            lines.append(f"[knowledge: not searched ({self.knowledge_skipped_reason})]")
        if self.search_cache_hits:
            lines.append(f"[cache hits: {self.search_cache_hits}]")
        if self.tool_calls_blocked:
            lines.append(f"[tool calls blocked by budget: {self.tool_calls_blocked}]")
        return "\n".join(lines)
