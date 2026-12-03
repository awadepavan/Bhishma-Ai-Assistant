"""Construction of the primary Bhishma agent.

A factory rather than a module-level singleton: tests need to build agents with
fakes, and the memory tools need to be attachable per deployment.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agents import Agent

from app.agents.instructions import build_instructions, dynamic_instructions
from app.agents.memory_tools import MEMORY_TOOLS
from app.config import Settings
from app.providers.registry import build_model
from app.tools.external import EXTERNAL_TOOLS

AGENT_NAME = "Bhishma"


def build_bhishma_agent(
    *,
    known_context: str | None = None,
    tools: Sequence[Any] | None = None,
    settings: Settings | None = None,
    model: Any | None = None,
    with_memory_tools: bool = True,
    with_external_tools: bool = True,
) -> Agent:
    """Build a ready-to-run Bhishma agent.

    Args:
        known_context: Static memory context. Normally left unset: instructions
            are generated per run from the run context instead, so one agent
            object can serve every turn with that turn's memories.
        tools: Overrides the default memory tool set.
        settings: Overrides the cached settings; used by tests.
        model: Overrides the provider-built model; used by tests.
        with_memory_tools: Attach the memory tools. Disabled in tests that
            assert on plain conversational behaviour.
        with_external_tools: Attach calculator, clock, weather and web search.
            Attaching a tool only makes it possible: each is shown to the
            model only when configured and when routing says the turn needs it.
    """
    if tools is not None:
        resolved_tools = list(tools)
    else:
        resolved_tools = []
        if with_memory_tools:
            resolved_tools.extend(MEMORY_TOOLS)
        if with_external_tools:
            resolved_tools.extend(EXTERNAL_TOOLS)

    # A fixed string when the caller supplied context; otherwise a callable the
    # SDK invokes per run, which is how each turn sees its own memories.
    instructions = (
        build_instructions(known_context) if known_context is not None else dynamic_instructions
    )

    return Agent(
        name=AGENT_NAME,
        instructions=instructions,
        model=model if model is not None else build_model(settings),
        tools=resolved_tools,
    )
