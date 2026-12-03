"""Which tools exist, which are usable, and the providers behind them.

Tools themselves are module-level `FunctionTool` objects, like the memory
tools, so one agent serves every turn. What varies per deployment — which
providers are configured — lives in `ToolServices`, handed to tools through
the run context. What varies per turn — which tools this request needs — is
the `CapabilityDecision`. A tool is shown to the model only when both agree.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.capabilities.models import ToolGroup
from app.config import Settings
from app.tools.weather import OpenMeteoWeatherProvider, WeatherProvider
from app.tools.web_search import TavilySearchProvider, WebSearchProvider

logger = logging.getLogger(__name__)


@dataclass
class ToolServices:
    """The configured providers for one deployment."""

    calculator: bool = True
    clock: bool = True
    weather: WeatherProvider | None = None
    web_search: WebSearchProvider | None = None
    timeout: float = 10.0

    @property
    def available_groups(self) -> frozenset[ToolGroup]:
        groups = set()
        if self.calculator:
            groups.add(ToolGroup.calculator)
        if self.clock:
            groups.add(ToolGroup.clock)
        if self.weather is not None:
            groups.add(ToolGroup.weather)
        if self.web_search is not None:
            groups.add(ToolGroup.web_search)
        return frozenset(groups)

    @classmethod
    def from_settings(cls, settings: Settings) -> ToolServices:
        """Build providers. Constructing one never makes a request."""
        weather = (
            OpenMeteoWeatherProvider(timeout=settings.tool_timeout_seconds)
            if settings.weather_tool_enabled
            else None
        )
        web_search = None
        if settings.web_search_tool_enabled and settings.tavily_api_key is not None:
            key = settings.tavily_api_key.get_secret_value().strip()
            if key:
                web_search = TavilySearchProvider(key, timeout=settings.tool_timeout_seconds)
        return cls(
            calculator=settings.calculator_tool_enabled,
            clock=settings.clock_tool_enabled,
            weather=weather,
            web_search=web_search,
            timeout=settings.tool_timeout_seconds,
        )


@dataclass(frozen=True)
class ToolDescriptor:
    name: str
    group: str
    description: str
    available: bool


class ToolRegistry:
    """Every tool Bhishma has, grouped, with what is usable right now."""

    def __init__(self, services: ToolServices) -> None:
        self.services = services

    def tools(self) -> list:
        # Imported here: the memory tools import the run context, and the run
        # context refers back to this module for its type.
        from app.agents.memory_tools import MEMORY_TOOLS
        from app.tools.external import EXTERNAL_TOOLS

        return [*MEMORY_TOOLS, *EXTERNAL_TOOLS]

    def descriptors(self) -> list[ToolDescriptor]:
        from app.agents.memory_tools import MEMORY_TOOLS
        from app.tools.external import EXTERNAL_TOOLS, TOOL_GROUPS

        available = self.services.available_groups
        found = [
            ToolDescriptor(tool.name, "memory", tool.description or "", True)
            for tool in MEMORY_TOOLS
        ]
        for tool in EXTERNAL_TOOLS:
            group = TOOL_GROUPS[tool.name]
            found.append(
                ToolDescriptor(tool.name, group.value, tool.description or "", group in available)
            )
        return found
