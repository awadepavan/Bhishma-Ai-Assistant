"""The decision a turn is prepared from."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, computed_field


class Capability(str, Enum):
    """What a turn can draw on besides the conversation itself."""

    DIRECT_LLM = "direct_llm"
    MEMORY = "memory"
    RAG = "rag"
    TOOLS = "tools"


class ToolGroup(str, Enum):
    """Families of non-memory tools, routed and exposed as a unit.

    `actions` has no tools registered today. It exists so a request to book,
    send or check availability is recognised as needing something Bhishma
    lacks, rather than being answered as if it were a general question.
    """

    calculator = "calculator"
    clock = "clock"
    weather = "weather"
    web_search = "web_search"
    actions = "actions"


# How a missing capability is named to the model and in the debug view.
TOOL_GROUP_DESCRIPTIONS: dict[ToolGroup, str] = {
    ToolGroup.calculator: "exact calculation",
    ToolGroup.clock: "current date and time lookup",
    ToolGroup.weather: "live weather",
    ToolGroup.web_search: "live web search",
    ToolGroup.actions: "bookings, messages and other actions in external systems",
}


class CapabilityDecision(BaseModel):
    """Which capabilities one turn uses, and why.

    `use_tools` and `use_direct_llm` are derived rather than stored, so the
    four flags can never contradict each other. `reasons` holds short codes
    such as `entity_mention` or `weather_intent` — never message text — so a
    decision is always safe to log.
    """

    model_config = ConfigDict(frozen=True)

    use_memory: bool = False
    use_rag: bool = False
    # Tool groups this turn needs and can actually use.
    tool_groups: frozenset[ToolGroup] = frozenset()
    # Tool groups this turn needs but that are not configured. The model is
    # told plainly, so it says it cannot rather than inventing a result.
    unavailable_tools: frozenset[ToolGroup] = frozenset()
    reasons: tuple[str, ...] = ()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def use_tools(self) -> bool:
        return bool(self.tool_groups or self.unavailable_tools)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def use_direct_llm(self) -> bool:
        return not (self.use_memory or self.use_rag or self.use_tools)

    @property
    def reason(self) -> str | None:
        return ", ".join(self.reasons) or None

    @property
    def capabilities(self) -> list[Capability]:
        if self.use_direct_llm:
            return [Capability.DIRECT_LLM]
        chosen = []
        if self.use_memory:
            chosen.append(Capability.MEMORY)
        if self.use_rag:
            chosen.append(Capability.RAG)
        if self.use_tools:
            chosen.append(Capability.TOOLS)
        return chosen

    def label(self) -> str:
        """`MEMORY + RAG`, the form the debug view prints."""
        return " + ".join(capability.name for capability in self.capabilities)

    def allows(self, group: ToolGroup) -> bool:
        return group in self.tool_groups
