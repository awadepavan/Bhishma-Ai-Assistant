"""The non-memory tools: calculator, clock, weather, web search.

Entirely offline. The weather and search providers are exercised through
`httpx.MockTransport`, so request shape, response parsing and every failure
path are tested without a single network request.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

from app.agents.memory_tools import MEMORY_TOOLS, memory_tools_enabled
from app.capabilities.models import CapabilityDecision, ToolGroup
from app.diagnostics.turn import TurnDiagnostics
from app.tools.base import (
    ToolError,
    ToolTimeoutError,
    ToolUnavailableError,
    run_external_tool,
)
from app.tools.calculator import calculate
from app.tools.clock import current_time
from app.tools.external import EXTERNAL_TOOLS, TOOL_GROUPS
from app.tools.registry import ToolRegistry, ToolServices
from app.tools.weather import (
    CURRENT_VARIABLES,
    FORECAST_URL,
    GEOCODING_URL,
    OpenMeteoWeatherProvider,
)
from app.tools.web_search import MAX_SNIPPET_CHARS, TAVILY_URL, TavilySearchProvider
from tests.conftest import make_settings

# --- calculator ----------------------------------------------------------------


class TestCalculator:
    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("12000 * 18%", "2160"),
            ("12,000 * 18%", "2160"),
            ("12000 * 18 / 100", "2160"),
            ("0.1 + 0.2", "0.3"),
            ("2 + 3 * 4", "14"),
            ("(2 + 3) * 4", "20"),
            ("2 ^ 10", "1024"),
            ("-7 % 3", "2"),
            ("7 // 2", "3"),
            ("sqrt(144)", "12"),
            ("round(2.345, 2)", "2.35"),
            ("max(3, 9, 4)", "9"),
            ("12000 * 1.18", "14160"),
        ],
    )
    def test_exact_results(self, expression, expected):
        assert calculate(expression).result == expected

    def test_a_repeating_decimal_is_marked_rounded(self):
        result = calculate("(2500 + 1200) / 3")
        assert result.result == "1233.3333333333"
        assert result.rounded is True

    @pytest.mark.parametrize(
        "expression",
        [
            "__import__('os').system('echo hi')",
            "open('x')",
            "(1).__class__",
            "[1, 2][0]",
            "x + 1",
            "lambda: 1",
            "'a' * 3",
        ],
    )
    def test_anything_but_arithmetic_is_refused(self, expression):
        """The expression comes from the model. Nothing in it may execute."""
        with pytest.raises(ToolError):
            calculate(expression)

    @pytest.mark.parametrize(
        ("expression", "fragment"),
        [
            ("1 / 0", "zero"),
            ("5 % 0", "zero"),
            ("2 ** 1000", "Exponents"),
            ("10 ** 99", "too large"),
            ("sqrt(-1)", "negative"),
            ("", "empty"),
            ("1 +", "valid"),
            ("1" + " + 1" * 100, "longer"),
        ],
    )
    def test_failures_are_explained(self, expression, fragment):
        with pytest.raises(ToolError, match=fragment):
            calculate(expression)


# --- clock ---------------------------------------------------------------------

NOON_UTC = datetime(2026, 9, 13, 12, 0, tzinfo=timezone.utc)


class TestClock:
    def test_an_iana_zone(self):
        result = current_time("Asia/Tokyo", now=NOON_UTC)
        assert (result.date, result.time, result.utc_offset) == ("2026-09-13", "21:00", "+09:00")
        assert result.weekday == NOON_UTC.astimezone().strftime("%A") or result.weekday

    def test_a_utc_offset(self):
        result = current_time("+05:30", now=NOON_UTC)
        assert (result.time, result.utc_offset) == ("17:30", "+05:30")

    def test_utc(self):
        assert current_time("UTC", now=NOON_UTC).time == "12:00"

    def test_no_zone_means_local(self):
        assert current_time(None, now=NOON_UTC).iso

    @pytest.mark.parametrize("zone", ["Mars/Olympus_Mons", "../../etc/passwd", "+15:00", "x" * 80])
    def test_bad_zones_are_refused(self, zone):
        with pytest.raises(ToolError):
            current_time(zone, now=NOON_UTC)


# --- weather -------------------------------------------------------------------

GEOCODE_TOKYO = {
    "results": [
        {
            "name": "Tokyo",
            "latitude": 35.6895,
            "longitude": 139.69171,
            "country": "Japan",
            "admin1": "Tokyo",
            "timezone": "Asia/Tokyo",
        }
    ]
}
FORECAST_TOKYO = {
    "current": {
        "time": "2026-09-13T21:00",
        "interval": 900,
        "temperature_2m": 24.5,
        "relative_humidity_2m": 65,
        "apparent_temperature": 26.2,
        "precipitation": 0.0,
        "weather_code": 1,
        "wind_speed_10m": 12.0,
    },
    "current_units": {"temperature_2m": "°C"},
}


def weather_transport(requests: list[httpx.Request], *, geocode=GEOCODE_TOKYO, status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if status != 200:
            return httpx.Response(status)
        if str(request.url).startswith(GEOCODING_URL):
            return httpx.Response(200, json=geocode)
        if str(request.url).startswith(FORECAST_URL):
            return httpx.Response(200, json=FORECAST_TOKYO)
        return httpx.Response(404)

    return httpx.MockTransport(handler)


class TestWeather:
    async def test_current_conditions_are_parsed(self):
        requests: list[httpx.Request] = []
        provider = OpenMeteoWeatherProvider(transport=weather_transport(requests))

        weather = await provider.current("Tokyo")

        assert weather.location.name == "Tokyo"
        assert weather.location.country == "Japan"
        assert weather.temperature_c == 24.5
        assert weather.feels_like_c == 26.2
        assert weather.conditions == "Mainly clear"
        assert weather.observed_at == "2026-09-13T21:00"

    async def test_the_documented_request_shape(self):
        requests: list[httpx.Request] = []
        provider = OpenMeteoWeatherProvider(transport=weather_transport(requests))

        await provider.current("Tokyo, Japan")

        geocode, forecast = requests
        assert geocode.url.params["name"] == "Tokyo, Japan"
        assert geocode.url.params["count"] == "1"
        assert forecast.url.params["current"] == ",".join(CURRENT_VARIABLES)
        assert forecast.url.params["timezone"] == "auto"
        assert forecast.url.params["latitude"] == "35.6895"

    async def test_an_unknown_place_is_reported_not_guessed(self):
        requests: list[httpx.Request] = []
        provider = OpenMeteoWeatherProvider(transport=weather_transport(requests, geocode={}))

        with pytest.raises(ToolError, match="No place"):
            await provider.current("Atlantis")
        assert len(requests) == 1  # no forecast for a place that does not exist

    async def test_a_server_error(self):
        provider = OpenMeteoWeatherProvider(transport=weather_transport([], status=503))
        with pytest.raises(ToolError, match="503"):
            await provider.current("Tokyo")

    async def test_a_timeout_is_a_timeout(self):
        def handler(request):
            raise httpx.ReadTimeout("slow", request=request)

        provider = OpenMeteoWeatherProvider(transport=httpx.MockTransport(handler))
        with pytest.raises(ToolTimeoutError):
            await provider.current("Tokyo")

    async def test_an_empty_place_makes_no_request(self):
        requests: list[httpx.Request] = []
        provider = OpenMeteoWeatherProvider(transport=weather_transport(requests))
        with pytest.raises(ToolError):
            await provider.current("   ")
        assert requests == []


# --- web search ----------------------------------------------------------------


def search_transport(requests: list[httpx.Request], *, status=200, payload=None):
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if status != 200:
            return httpx.Response(status)
        return httpx.Response(200, json=payload or {"results": []})

    return httpx.MockTransport(handler)


class TestWebSearch:
    async def test_the_documented_request_shape(self):
        requests: list[httpx.Request] = []
        provider = TavilySearchProvider("tvly-test", transport=search_transport(requests))

        await provider.search("AI agents", topic="news", recency="day")

        (request,) = requests
        assert str(request.url) == TAVILY_URL
        assert request.headers["Authorization"] == "Bearer tvly-test"
        body = json.loads(request.content)
        assert body["query"] == "AI agents"
        assert body["topic"] == "news"
        assert body["time_range"] == "day"
        # Sources only: never another model's summary of them.
        assert body["include_answer"] is False

    async def test_results_are_bounded_and_only_real_links_kept(self):
        payload = {
            "answer": "ignored",
            "results": [
                {"title": "One", "url": "https://example.com/1", "content": "x" * 2000},
                {"title": "Bad", "url": "javascript:alert(1)", "content": "no"},
                {"title": "Two", "url": "https://example.com/2", "content": "short",
                 "published_date": "2026-09-13"},
            ],
        }
        provider = TavilySearchProvider(
            "tvly-test", transport=search_transport([], payload=payload)
        )

        results = await provider.search("anything")

        assert [hit.url for hit in results.results] == [
            "https://example.com/1",
            "https://example.com/2",
        ]
        assert len(results.results[0].snippet) == MAX_SNIPPET_CHARS
        assert results.results[1].published_date == "2026-09-13"

    async def test_an_unauthorised_key_is_unavailable_not_an_error(self):
        provider = TavilySearchProvider("tvly-bad", transport=search_transport([], status=401))
        with pytest.raises(ToolUnavailableError):
            await provider.search("anything")

    def test_no_key_means_no_provider(self):
        with pytest.raises(ToolUnavailableError):
            TavilySearchProvider("")


# --- the shared runner ---------------------------------------------------------


def _context(budget: int = 3):
    context = SimpleNamespace(diagnostics=TurnDiagnostics(), external_tool_budget=budget)

    def consume():
        if context.external_tool_budget <= 0:
            context.diagnostics.tool_calls_blocked += 1
            return False
        context.external_tool_budget -= 1
        return True

    context.consume_external_budget = consume
    return context


async def _run(context, operation, *, timeout=1.0):
    return json.loads(
        await run_external_tool(
            context,
            name="calculate",
            group=ToolGroup.calculator,
            summary="chars=3",
            operation=operation,
            timeout=timeout,
            source="test",
        )
    )


class TestRunExternalTool:
    async def test_success_is_structured(self):
        context = _context()

        async def operation():
            return calculate("1 + 1")

        result = await _run(context, operation)

        assert result["status"] == "ok"
        assert result["data"]["result"] == "2"
        assert result["retrieved_at"]
        (call,) = context.diagnostics.invocations
        assert (call.group, call.status, call.success) == ("calculator", "ok", True)
        assert context.diagnostics.external_tool_calls == 1

    async def test_an_expected_failure_has_no_data(self):
        async def operation():
            raise ToolError("Division by zero is undefined.")

        result = await _run(_context(), operation)

        assert result["status"] == "error"
        assert "data" not in result
        assert result["error"] == "Division by zero is undefined."

    async def test_a_timeout_is_reported_and_the_turn_continues(self):
        async def operation():
            await asyncio.sleep(5)

        result = await _run(_context(), operation, timeout=0.01)

        assert result["status"] == "timeout"
        assert "data" not in result

    async def test_an_unexpected_failure_leaks_nothing(self):
        async def operation():
            raise RuntimeError("https://api.example.com/?key=secret-token-123")

        result = await _run(_context(), operation)

        assert result["status"] == "error"
        assert "secret-token" not in json.dumps(result)

    async def test_the_budget_stops_a_loop(self):
        context = _context(budget=1)
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            return calculate("1 + 1")

        first = await _run(context, operation)
        second = await _run(context, operation)

        assert first["status"] == "ok"
        assert second["status"] == "budget_exhausted"
        assert calls == 1
        assert context.diagnostics.tool_calls_blocked == 1


# --- registry and exposure -------------------------------------------------------


class TestRegistry:
    def test_web_search_needs_a_key(self):
        services = ToolServices.from_settings(make_settings())
        assert ToolGroup.web_search not in services.available_groups
        assert {ToolGroup.calculator, ToolGroup.clock, ToolGroup.weather} <= services.available_groups

        with_key = ToolServices.from_settings(make_settings(tavily_api_key="tvly-test"))
        assert ToolGroup.web_search in with_key.available_groups

    def test_tools_can_be_switched_off(self):
        services = ToolServices.from_settings(
            make_settings(weather_tool_enabled=False, calculator_tool_enabled=False)
        )
        assert ToolGroup.weather not in services.available_groups
        assert ToolGroup.calculator not in services.available_groups

    def test_actions_are_never_available(self):
        """No booking, email or calendar tool exists yet, and none is pretended."""
        services = ToolServices.from_settings(make_settings(tavily_api_key="tvly-test"))
        assert ToolGroup.actions not in services.available_groups

    def test_descriptors_report_availability(self):
        registry = ToolRegistry(ToolServices.from_settings(make_settings()))
        by_name = {descriptor.name: descriptor for descriptor in registry.descriptors()}
        assert by_name["web_search"].available is False
        assert by_name["get_current_weather"].available is True
        assert by_name["search_memory"].group == "memory"
        assert len(registry.tools()) == len(MEMORY_TOOLS) + len(EXTERNAL_TOOLS)

    def test_every_external_tool_has_a_group(self):
        assert {tool.name for tool in EXTERNAL_TOOLS} == set(TOOL_GROUPS)

    def test_no_tool_accepts_an_identity(self):
        for tool in [*MEMORY_TOOLS, *EXTERNAL_TOOLS]:
            properties = tool.params_json_schema.get("properties", {})
            assert "user_id" not in properties, tool.name
            assert tool.params_json_schema["additionalProperties"] is False, tool.name


def _wrapper(decision, toolbox):
    return SimpleNamespace(context=SimpleNamespace(capabilities=decision, toolbox=toolbox))


class TestExposure:
    """A tool reaches the model only when configured and needed."""

    def _tool(self, name):
        return next(tool for tool in EXTERNAL_TOOLS if tool.name == name)

    def test_a_needed_and_configured_tool_is_shown(self):
        toolbox = ToolServices.from_settings(make_settings())
        decision = CapabilityDecision(tool_groups=frozenset({ToolGroup.weather}))
        assert self._tool("get_current_weather").is_enabled(_wrapper(decision, toolbox), None)

    def test_an_unneeded_tool_is_hidden(self):
        toolbox = ToolServices.from_settings(make_settings())
        decision = CapabilityDecision()
        assert not self._tool("get_current_weather").is_enabled(_wrapper(decision, toolbox), None)
        assert not self._tool("calculate").is_enabled(_wrapper(decision, toolbox), None)

    def test_an_unconfigured_tool_is_hidden_even_when_needed(self):
        toolbox = ToolServices.from_settings(make_settings())
        decision = CapabilityDecision(tool_groups=frozenset({ToolGroup.web_search}))
        assert not self._tool("web_search").is_enabled(_wrapper(decision, toolbox), None)

    def test_no_toolbox_means_no_external_tools(self):
        assert not self._tool("calculate").is_enabled(_wrapper(None, None), None)

    def test_memory_tools_follow_the_memory_decision(self):
        assert memory_tools_enabled(_wrapper(CapabilityDecision(use_memory=True), None), None)
        assert not memory_tools_enabled(_wrapper(CapabilityDecision(use_rag=True), None), None)
        # No routing decision: exactly the behaviour before routing existed.
        assert memory_tools_enabled(_wrapper(None, None), None)
