"""Current weather from Open-Meteo.

Chosen because it needs no API key for non-commercial use, so the tool works
the moment it is enabled and there is no secret to manage. Two requests per
lookup: geocoding turns a place name into coordinates, then the forecast
endpoint returns current conditions for them.

Endpoints and field names were taken from Open-Meteo's own documentation:
https://open-meteo.com/en/docs/geocoding-api and https://open-meteo.com/en/docs

The place name the user asked about is sent to Open-Meteo. Nothing else is.
"""

from __future__ import annotations

from typing import Protocol

import httpx
from pydantic import BaseModel

from app.tools.base import ToolError, ToolTimeoutError

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SOURCE = "Open-Meteo (open-meteo.com)"

CURRENT_VARIABLES = (
    "temperature_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "precipitation",
    "weather_code",
    "wind_speed_10m",
)
MAX_LOCATION_CHARS = 100

# WMO weather interpretation codes, as documented by Open-Meteo.
WMO_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


class WeatherLocation(BaseModel):
    name: str
    country: str | None = None
    region: str | None = None
    latitude: float
    longitude: float
    timezone: str | None = None


class CurrentWeather(BaseModel):
    location: WeatherLocation
    observed_at: str | None = None
    temperature_c: float | None = None
    feels_like_c: float | None = None
    relative_humidity_percent: float | None = None
    precipitation_mm: float | None = None
    wind_speed_kmh: float | None = None
    weather_code: int | None = None
    conditions: str | None = None


class WeatherProvider(Protocol):
    name: str

    async def current(self, location: str) -> CurrentWeather: ...


def clean_location(location: str) -> str:
    text = " ".join((location or "").split())
    if not text:
        raise ToolError("A place name is required.")
    if len(text) > MAX_LOCATION_CHARS:
        raise ToolError(f"The place name is longer than {MAX_LOCATION_CHARS} characters.")
    return text


class OpenMeteoWeatherProvider:
    name = "open-meteo"

    def __init__(
        self, *, timeout: float = 10.0, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._timeout = timeout
        self._transport = transport

    async def current(self, location: str) -> CurrentWeather:
        query = clean_location(location)
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, transport=self._transport
            ) as client:
                place = await self._geocode(client, query)
                current = await self._conditions(client, place)
        except httpx.TimeoutException as exc:
            raise ToolTimeoutError("The weather service did not respond in time.") from exc
        except httpx.HTTPStatusError as exc:
            raise ToolError(
                f"The weather service returned an error ({exc.response.status_code})."
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ToolError("The weather service could not be reached.") from exc
        return current

    async def _geocode(self, client: httpx.AsyncClient, query: str) -> WeatherLocation:
        response = await client.get(
            GEOCODING_URL,
            params={"name": query, "count": 1, "language": "en", "format": "json"},
        )
        response.raise_for_status()
        results = response.json().get("results") or []
        if not results:
            raise ToolError(f"No place matching {query!r} was found.")
        place = results[0]
        return WeatherLocation(
            name=place.get("name") or query,
            country=place.get("country"),
            region=place.get("admin1"),
            latitude=place["latitude"],
            longitude=place["longitude"],
            timezone=place.get("timezone"),
        )

    async def _conditions(
        self, client: httpx.AsyncClient, place: WeatherLocation
    ) -> CurrentWeather:
        response = await client.get(
            FORECAST_URL,
            params={
                "latitude": place.latitude,
                "longitude": place.longitude,
                "current": ",".join(CURRENT_VARIABLES),
                "timezone": "auto",
            },
        )
        response.raise_for_status()
        current = response.json().get("current") or {}
        if not current:
            raise ToolError("The weather service returned no current conditions.")
        code = current.get("weather_code")
        return CurrentWeather(
            location=place,
            observed_at=current.get("time"),
            temperature_c=current.get("temperature_2m"),
            feels_like_c=current.get("apparent_temperature"),
            relative_humidity_percent=current.get("relative_humidity_2m"),
            precipitation_mm=current.get("precipitation"),
            wind_speed_kmh=current.get("wind_speed_10m"),
            weather_code=code,
            conditions=WMO_CODES.get(code) if isinstance(code, int) else None,
        )
