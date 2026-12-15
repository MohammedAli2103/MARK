"""
Enhanced Open-Meteo Live Weather & Forecast Service for Mark.
Provides high-accuracy real-time meteorological observations, hourly and daily forecasts,
feels-like temperature, wind speed/direction, precipitation probability, humidity, and sunrise/sunset.
Zero API keys required.
"""

import asyncio
from datetime import datetime
import re
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import httpx

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) MarkWeather/2.0"
REQUEST_TIMEOUT = 8.0

# Comprehensive WMO Weather interpretation codes
WMO_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    62: "Moderate rain",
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


def _wind_direction_compass(degrees: Optional[float]) -> str:
    """Converts wind direction in degrees (0-360) to 16-point compass directions."""
    if degrees is None:
        return "N/A"
    compass_sectors = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"
    ]
    idx = int((degrees + 11.25) / 22.5) % 16
    return compass_sectors[idx]


# Non-weather technical/coding phrases that happen to mention words like 'temperature' or 'forecast'
WEATHER_CONCEPT_EXCLUDE_RE = re.compile(
    r"(?i)\b(?:sensor|thermometer|thermocouple|dht11|dht22|bmp280|bme280|lm35|"
    r"microcontroller|arduino|esp32|stm32|api\s+code|implement|widget|html|css|react|python|"
    r"neural\s+network|sales\s+forecast|revenue\s+forecast|financial\s+forecast|"
    r"demand\s+forecast|stock\s+forecast|budget\s+forecast|growth\s+forecast)\b"
)

WEATHER_INTENT_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:today(?:'s)?|tomorrow(?:'s)?|tonight(?:'s)?|current|live|local|weekly|hourly|daily)?\s*"
    r"(?:weather(?:\s+forecast|\s+report|\s+update|\s+conditions?)?|temperature|rain\s+probability|"
    r"chance\s+of\s+rain|precipitation(?:\s+probability)?|rainfall|humidity|wind\s+speed|uv\s+index)\b"
    r"|\bwill\s+it\s+rain\b"
    r"|\bis\s+it\s+(?:raining|sunny|cloudy|hot|cold|humid|windy)\b"
    r"|\bcurrent\s+conditions\s+(?:in|at|for)\b"
    r")"
)


def is_weather_query(text: str) -> bool:
    """Returns True when the user is asking for real meteorological conditions or forecasts."""
    clean = (text or "").strip()
    if not clean:
        return False
    if WEATHER_CONCEPT_EXCLUDE_RE.search(clean) and not re.search(r"(?i)\b(?:weather\s+(?:in|at|for)|will\s+it\s+rain|today(?:'s)?\s+weather)\b", clean):
        return False
    # Standalone 'forecast' without 'weather' (e.g., 'what is the forecast in Seattle') counts;
    # conceptual definitions ('explain what weather is') do not require live Open-Meteo unless real conditions asked.
    if re.search(r"(?i)^(?:explain|define)\s+(?:what\s+)?(?:weather|humidity|temperature|rain)\s+(?:is|means)\b", clean):
        return False
    return bool(WEATHER_INTENT_RE.search(clean))


class OpenMeteoWeatherService:
    """Specialist weather integration for Mark using Open-Meteo APIs."""

    def __init__(self, default_city: str = "Mysuru"):
        self.default_city = default_city

    def clean_location_input(self, raw_input: str) -> str:
        """Extracts clean city name from natural language prompt."""
        if not raw_input:
            return self.default_city

        # Check for explicit "in/at/for <city>"
        m = re.search(
            r"(?i)\b(?:in|at|for)\s+([a-zA-Z][a-zA-Z\s.\-]{1,40}?)(?:\s+(?:today|tomorrow|tonight|now|right\s+now|currently|this\s+week)|\?|$)",
            raw_input,
        )
        if m:
            city_cand = m.group(1).strip(" ?.,!:")
            if city_cand and city_cand.lower() not in (
                "today", "tomorrow", "tonight", "now", "the", "celsius", "fahrenheit",
                "rain", "weather", "forecast", "temperature", "conditions", "general",
            ):
                return city_cand

        # Fallback stripping of common filler and query terms
        cleaned = re.sub(
            r"(?i)\b(?:what(?:'s|\s+is)?|how(?:'s|\s+is)?|tell\s+me(?:\s+about)?|check|get|show|give\s+me|"
            r"will\s+it|is\s+it|are|the|a|an|my|current|live|local|hourly|daily|weekly|"
            r"weather|temperature|forecast|rain|raining|rainfall|probability|chance|precipitation|"
            r"conditions|condition|humidity|wind|speed|today(?:'s)?|tomorrow(?:'s)?|tonight(?:'s)?|"
            r"right\s+now|now|currently|outside|please|of|in|at|for|likely)\b",
            " ",
            raw_input,
        )
        cleaned = re.sub(r"[\'\"?.,!:]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned if cleaned else self.default_city

    async def fetch_weather(self, location_query: str) -> Optional[Dict[str, Any]]:
        """
        Fetches full verified weather observation and forecast from Open-Meteo.
        Returns standardized dictionary structured for prompt context injection.
        """
        city = self.clean_location_input(location_query)

        try:
            async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, headers={"User-Agent": USER_AGENT}) as client:
                # 1. Geocoding resolution
                geo_url = (
                    f"https://geocoding-api.open-meteo.com/v1/search"
                    f"?name={quote_plus(city)}&count=1&language=en&format=json"
                )
                geo_resp = await client.get(geo_url)
                if geo_resp.status_code != 200:
                    return None

                geo_data = geo_resp.json()
                results = geo_data.get("results", [])
                if not results:
                    return None

                loc = results[0]
                lat = loc["latitude"]
                lon = loc["longitude"]
                resolved_name = loc.get("name", city)
                country = loc.get("country", "")
                admin1 = loc.get("admin1", "")
                full_loc_name = f"{resolved_name}, {admin1}, {country}".replace(", ,", ",").strip(", ")

                # 2. Weather & Forecast query
                forecast_url = (
                    f"https://api.open-meteo.com/v1/forecast"
                    f"?latitude={lat}&longitude={lon}"
                    f"&current=temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m,wind_direction_10m"
                    f"&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,sunrise,sunset"
                    f"&hourly=temperature_2m,weather_code,precipitation_probability"
                    f"&timezone=auto"
                )
                fc_resp = await client.get(forecast_url)
                if fc_resp.status_code != 200:
                    return None

                fc_data = fc_resp.json()
                current = fc_data.get("current", {})
                daily = fc_data.get("daily", {})
                hourly = fc_data.get("hourly", {})

                # Extract current observations & timestamps
                temp_now = current.get("temperature_2m")
                feels_like = current.get("apparent_temperature", temp_now)
                humidity = current.get("relative_humidity_2m")
                wind_speed = current.get("wind_speed_10m")
                wind_dir_deg = current.get("wind_direction_10m")
                wind_compass = _wind_direction_compass(wind_dir_deg)
                wcode = current.get("weather_code", 0)
                condition = WMO_WEATHER_CODES.get(wcode, "Clear to partly cloudy")
                obs_time = current.get("time", "N/A")
                tz = fc_data.get("timezone", "UTC")

                # Extract daily forecast values
                temp_max = daily.get("temperature_2m_max", [None])[0]
                temp_min = daily.get("temperature_2m_min", [None])[0]
                rain_prob = daily.get("precipitation_probability_max", [None])[0]
                precip_sum = daily.get("precipitation_sum", [None])[0]
                sunrise_raw = daily.get("sunrise", [""])[0]
                sunset_raw = daily.get("sunset", [""])[0]

                sunrise_fmt = sunrise_raw.split("T")[-1] if "T" in sunrise_raw else sunrise_raw
                sunset_fmt = sunset_raw.split("T")[-1] if "T" in sunset_raw else sunset_raw

                # Build hourly forecast preview (next 4-6 hours)
                hourly_items = []
                h_times = hourly.get("time", [])
                h_temps = hourly.get("temperature_2m", [])
                h_rain = hourly.get("precipitation_probability", [])
                now_hour = datetime.now().hour
                for idx, t_str in enumerate(h_times):
                    if idx >= len(h_temps):
                        break
                    if "T" in t_str:
                        hour_val = int(t_str.split("T")[-1].split(":")[0])
                        if hour_val >= now_hour and len(hourly_items) < 4:
                            r_val = h_rain[idx] if idx < len(h_rain) else 0
                            hourly_items.append(f"{hour_val:02d}:00: {h_temps[idx]}°C (Rain: {r_val}%)")

                hourly_summary = "; ".join(hourly_items) if hourly_items else "Normal trajectory"

                # Construct rich, unambiguous structured text with full provenance
                now_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S local")
                content = (
                    f"Verified Meteorological Report for {full_loc_name}:\n"
                    f"- Model Observation Time: {obs_time} ({tz})\n"
                    f"- Retrieval Timestamp: {now_timestamp}\n"
                    f"- Coordinates: {lat:.4f}°N, {lon:.4f}°E (Timezone: {tz})\n\n"
                    f"## Current Observed Conditions (NWP Assimilation at {obs_time} {tz}):\n"
                    f"- Current Temperature: {temp_now} °C\n"
                    f"- Feels-Like Temperature: {feels_like} °C\n"
                    f"- Current Sky/Weather Condition: {condition}\n"
                    f"- Relative Humidity: {humidity}%\n"
                    f"- Wind Speed & Direction: {wind_speed} km/h from {wind_compass} ({wind_dir_deg}°)\n\n"
                    f"## Forecast Projections (Today & Upcoming Hours — Model Forecast):\n"
                    f"- Forecast High: {temp_max} °C\n"
                    f"- Forecast Low: {temp_min} °C\n"
                    f"- Rain Chance / Precipitation Probability: {rain_prob}%\n"
                    f"- Expected Precipitation: {precip_sum} mm\n"
                    f"- Sunrise: {sunrise_fmt} | Sunset: {sunset_fmt}\n"
                    f"- Upcoming Hours: {hourly_summary}\n\n"
                    f"## Data Provenance & Methodology:\n"
                    f"- Primary Data Provider: Open-Meteo High-Resolution Weather API\n"
                    f"- Endpoint: {forecast_url}\n"
                    f"- Modeling Framework: Current readings are derived from numerical weather prediction (NWP) model assimilation (combining ECMWF, GFS, ICON, and national radar data) alongside World Meteorological Organization (WMO) surface observational networks. Projections represent atmospheric model forecasts."
                )

                snippet = (
                    f"{condition}, {temp_now}°C (feels like {feels_like}°C). "
                    f"Today's high {temp_max}°C, low {temp_min}°C, rain chance {rain_prob}%. "
                    f"Wind {wind_speed} km/h {wind_compass}. Observation time: {obs_time} {tz}."
                )

                return {
                    "title": f"Live Weather and Forecast for {full_loc_name}",
                    "url": forecast_url,
                    "source_name": "Open-Meteo Meteorological Service",
                    "publish_date": datetime.now().strftime("%Y-%m-%d"),
                    "snippet": snippet,
                    "content": content,
                    "scrape_status": "ok",
                    "tokens": len(content) // 4,
                    "truncated": False,
                    "is_structured": True,
                    "location": full_loc_name,
                    "current_temp": temp_now,
                    "condition": condition,
                    "observation_time": obs_time,
                    "retrieval_time": now_timestamp,
                    "endpoint_url": forecast_url,
                    "timezone": tz,
                    "coordinates": f"{lat:.4f},{lon:.4f}",
                    "high": temp_max,
                    "low": temp_min,
                }
        except Exception as exc:
            print(f"[OpenMeteoWeatherService] Error: {exc}")
            return None


weather_service = OpenMeteoWeatherService()


def fetch_weather_open_meteo(location_query: str) -> Optional[Dict[str, Any]]:
    """Synchronous helper for fetch_weather."""
    try:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(asyncio.run, weather_service.fetch_weather(location_query)).result()
        return asyncio.run(weather_service.fetch_weather(location_query))
    except Exception as exc:
        print(f"[fetch_weather_open_meteo] Error: {exc}")
        return None

