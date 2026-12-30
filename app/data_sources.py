"""Live and demo input adapters for the dashboard."""

from __future__ import annotations

from io import StringIO
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
import os
import time
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config import ROOT_DIR
from src.data.fetch_openmeteo import DARUSSALAM_LAT, DARUSSALAM_LON, HOURLY_VARS

OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENMETEO_AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
LIVE_PM25_ALIGNMENT_LAG_HOURS = 2
WEATHER_COLUMNS = ["era5_temp", "era5_rh", "era5_ws", "era5_wd", "era5_precip", "era5_pressure"]
WEATHER_API_COLUMNS = [
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
    "wind_direction_10m", "precipitation", "surface_pressure",
]
WEATHER_SNAPSHOT_URL = "https://raw.githubusercontent.com/raiyan-mahmud-git/dhaka-pm25-forecaster/live-data/weather.json"
WEATHER_FAILURE_TTL_SECONDS = 300
WEATHER_CACHE_TTL_SECONDS = 1800
OPENMETEO_MAX_INLINE_RETRY_AFTER_SECONDS = 2.0
_weather_failure_until = 0.0
_weather_failure_message: str | None = None
_logger = logging.getLogger(__name__)


def live_csv_url() -> str | None:
    override = os.getenv("LIVE_PM25_CSV_URL")
    if override:
        return override
    try:
        import streamlit as st

        override = st.secrets.get("LIVE_PM25_CSV_URL")
    except Exception:  # Streamlit secrets are absent in local and test environments.
        override = None
    return str(override) if override else None


def parse_recent_pm25_csv(text: str) -> pd.DataFrame:
    """Parse persisted live readings into the model's local hour-ending index."""
    frame = pd.read_csv(StringIO(text))
    required = {"timestamp", "pm25", "status"}
    if not required.issubset(frame.columns):
        raise ValueError(f"live PM2.5 CSV must contain {sorted(required)}")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame["pm25"] = pd.to_numeric(frame["pm25"], errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    frame.index.name = "timestamp"
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame


def fetch_live_pm25_csv(url: str | None = None, timeout: float = 10.0) -> pd.DataFrame:
    resolved_url = url or live_csv_url()
    if not resolved_url:
        raise ValueError("No live PM2.5 CSV URL is configured.")
    response = requests.get(resolved_url, timeout=timeout)
    response.raise_for_status()
    return parse_recent_pm25_csv(response.text)


def parse_openmeteo_payload(payload: dict[str, Any]) -> pd.DataFrame:
    """Parse forecast JSON and shift raw local-hour weather onto hour-ending rows."""
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ValueError("Open-Meteo response is missing hourly time data")
    raw_times = pd.DatetimeIndex(pd.to_datetime(hourly["time"], errors="coerce"))
    frame = pd.DataFrame(index=raw_times)
    mapping = dict(zip(WEATHER_API_COLUMNS, WEATHER_COLUMNS, strict=True))
    for api_name, model_name in mapping.items():
        values = hourly.get(api_name)
        if values is None or len(values) != len(raw_times):
            raise ValueError(f"Open-Meteo response has invalid {api_name} values")
        frame[model_name] = pd.to_numeric(values, errors="coerce")
    frame.index = frame.index + pd.Timedelta(hours=1)
    frame.index.name = "timestamp"
    frame["weather_data_type"] = "MODELED_OPENMETEO_FORECAST"
    return frame.sort_index()


def openmeteo_request_params() -> dict[str, Any]:
    """Use the same location, six variables, timezone, and wind units as training."""
    return {
        "latitude": DARUSSALAM_LAT,
        "longitude": DARUSSALAM_LON,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "Asia/Dhaka",
        "wind_speed_unit": "ms",
        "past_days": 3,
        "forecast_days": 4,
    }


def fetch_openmeteo_weather(timeout: float = 5.0, retries: int = 1) -> pd.DataFrame:
    """Fetch weather, retry transient errors, and briefly suppress repeat failures."""
    global _weather_failure_until, _weather_failure_message
    if _weather_failure_until > time.monotonic() and _weather_failure_message:
        raise requests.HTTPError(_weather_failure_message)
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = requests.get(OPENMETEO_FORECAST_URL, params=openmeteo_request_params(), timeout=timeout)
            response.raise_for_status()
            result = parse_openmeteo_payload(response.json())
            _weather_failure_until = 0.0
            _weather_failure_message = None
            return result
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt < retries and _should_retry_openmeteo(exc):
                delay = _openmeteo_retry_delay(exc, attempt)
                if delay > OPENMETEO_MAX_INLINE_RETRY_AFTER_SECONDS:
                    # Avoid holding up the page for a long server Retry-After;
                    # surface the failure and let the timestamped snapshot serve instead.
                    break
                time.sleep(delay)
            else:
                break
    assert last_error is not None
    message = describe_openmeteo_error(last_error)
    _weather_failure_message = message
    _weather_failure_until = time.monotonic() + WEATHER_FAILURE_TTL_SECONDS
    _logger.error("Open-Meteo weather request failed: %s", message)
    raise requests.HTTPError(message, response=getattr(last_error, "response", None)) from last_error


def describe_openmeteo_error(exc: Exception) -> str:
    """Return a short, safe diagnostic with HTTP status and API reason when present."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    reason = None
    if response is not None:
        try:
            body = response.json()
            if isinstance(body, dict):
                reason = body.get("reason") or body.get("message")
        except (ValueError, TypeError, AttributeError):
            reason = None
        reason = _safe_diagnostic_text(reason)
    if status is not None:
        return f"HTTP {status}" + (f": {reason}" if reason else "")
    if isinstance(exc, requests.HTTPError):
        cached_message = _safe_diagnostic_text(str(exc).split(" for url:", 1)[0])
        if cached_message:
            return cached_message
    if isinstance(exc, requests.Timeout):
        return "request timed out"
    if isinstance(exc, requests.RequestException):
        return f"network error ({type(exc).__name__})"
    return _safe_diagnostic_text(str(exc)) or type(exc).__name__


def _safe_diagnostic_text(value: Any, limit: int = 240) -> str:
    if value is None:
        return ""
    text = " ".join(str(value).split())
    text = "".join(char for char in text if char.isprintable())
    return text[:limit]


def weather_snapshot_url() -> str:
    """Read an optional snapshot URL from environment or Streamlit secrets."""
    override = os.getenv("OPENMETEO_FALLBACK_URL")
    if not override:
        try:
            import streamlit as st
            override = st.secrets.get("OPENMETEO_FALLBACK_URL")
        except Exception:  # Streamlit secrets are absent in local and test environments.
            override = None
    return str(override or WEATHER_SNAPSHOT_URL)


def parse_weather_snapshot(payload: dict[str, Any], now_label: pd.Timestamp) -> tuple[pd.DataFrame, float]:
    """Parse a published hourly snapshot and return its age in hours."""
    generated = pd.Timestamp(payload.get("generated_at"))
    if generated.tzinfo is None:
        raise ValueError("Weather snapshot generated_at must include a timezone")
    now = pd.Timestamp(now_label)
    if now.tzinfo is None:
        now = now.tz_localize("Asia/Dhaka")
    age = max(0.0, (now.tz_convert("UTC") - generated.tz_convert("UTC")).total_seconds() / 3600)
    rows = payload.get("hours")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Weather snapshot has no hourly rows")
    frame = pd.DataFrame(rows)
    if "timestamp" not in frame:
        raise ValueError("Weather snapshot rows are missing timestamps")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    frame.index.name = "timestamp"
    required = set(WEATHER_COLUMNS)
    if not required.issubset(frame.columns):
        raise ValueError("Weather snapshot is missing required weather variables")
    frame = frame[WEATHER_COLUMNS].apply(pd.to_numeric, errors="coerce")
    frame["weather_data_type"] = "MODELED_OPENMETEO_GITHUB_SNAPSHOT"
    if frame.empty:
        raise ValueError("Weather snapshot has no valid timestamps")
    return frame, age


def fetch_weather_snapshot(now_label: pd.Timestamp, timeout: float = 5.0) -> tuple[pd.DataFrame, float]:
    response = requests.get(weather_snapshot_url(), timeout=timeout)
    response.raise_for_status()
    return parse_weather_snapshot(response.json(), now_label)


def fetch_openmeteo_cams_pm25(
    now_label: pd.Timestamp,
    timeout: float = 20.0,
    retries: int = 1,
) -> pd.DataFrame:
    """Fetch modeled CAMS Global PM2.5 and align valid hours to issue time.

    The API's local hourly value at t-2h is aligned to the project feature row t.
    Future-valid values are discarded before they reach inference.
    """
    now = pd.Timestamp(now_label)
    if now.tzinfo is not None:
        raise ValueError("now_label must be a timezone-naive Asia/Dhaka timestamp")
    now = now.floor("h")
    params = {
        "latitude": DARUSSALAM_LAT,
        "longitude": DARUSSALAM_LON,
        "hourly": "pm2_5",
        "timezone": "Asia/Dhaka",
        "past_days": 10,
        "forecast_days": 3,
        "domains": "cams_global",
    }
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = requests.get(OPENMETEO_AIR_QUALITY_URL, params=params, timeout=timeout)
            response.raise_for_status()
            return parse_openmeteo_cams_payload(response.json(), now)
        except (requests.RequestException, ValueError, TypeError) as exc:
            last_error = exc
            if attempt < retries and _should_retry_openmeteo(exc):
                time.sleep(_openmeteo_retry_delay(exc, attempt))
    assert last_error is not None
    raise last_error


def _should_retry_openmeteo(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status is None or status == 429 or status >= 500


def _openmeteo_retry_delay(exc: Exception, attempt: int) -> float:
    response = getattr(exc, "response", None)
    retry_after = getattr(response, "headers", {}).get("Retry-After") if response is not None else None
    if retry_after is not None:
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            try:
                retry_at = parsedate_to_datetime(retry_after)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    return min(4.0, 0.5 * (2**attempt))


def parse_openmeteo_cams_payload(payload: dict[str, Any], now_label: pd.Timestamp) -> pd.DataFrame:
    """Parse the saved/API Air Quality response, apply the +2h feature lag, and clip future rows."""
    now = pd.Timestamp(now_label)
    if now.tzinfo is not None:
        raise ValueError("now_label must be a timezone-naive Asia/Dhaka timestamp")
    now = now.floor("h")
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ValueError("Open-Meteo Air Quality response is missing hourly time data")
    if payload.get("timezone") != "Asia/Dhaka":
        raise ValueError("Open-Meteo Air Quality response timezone is not Asia/Dhaka")
    times = pd.DatetimeIndex(pd.to_datetime(hourly["time"], errors="coerce"))
    values = hourly.get("pm2_5")
    if values is None or len(values) != len(times):
        raise ValueError("Open-Meteo Air Quality response has invalid pm2_5 values")
    frame = pd.DataFrame({"pm25": pd.to_numeric(values, errors="coerce")}, index=times)
    valid = np.isfinite(frame["pm25"]) & (frame["pm25"] >= 0)
    frame["status"] = np.where(valid, "ok", "no_reading")
    frame["data_type"] = "MODELED_OPENMETEO_CAMS_GLOBAL"
    frame.index = frame.index + pd.Timedelta(hours=LIVE_PM25_ALIGNMENT_LAG_HOURS)
    frame.index.name = "timestamp"
    frame = frame.loc[frame.index <= now].sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    if frame.empty or not frame["pm25"].notna().any():
        raise ValueError("Open-Meteo Air Quality returned no usable PM2.5 hours at or before now")
    return frame


def empty_weather() -> pd.DataFrame:
    return pd.DataFrame(columns=WEATHER_COLUMNS, index=pd.DatetimeIndex([], name="timestamp"))


def placeholder_demo_pm25(now_label: pd.Timestamp) -> pd.DataFrame:
    """Deterministic synthetic fallback; values are explicitly not observations."""
    now_label = pd.Timestamp(now_label).floor("h")
    index = pd.date_range(end=now_label, periods=400, freq="h", name="timestamp")
    hours = np.arange(len(index))
    day_cycle = 18 * np.sin(2 * np.pi * (index.hour.to_numpy() - 7) / 24)
    weekly_cycle = 11 * np.sin(2 * np.pi * hours / (24 * 7))
    values = np.clip(82 + day_cycle + weekly_cycle, 8, None)
    return pd.DataFrame({"pm25": values, "status": "demo", "data_type": "SYNTHETIC_DEMO"}, index=index)


def load_bundled_demo_pm25(now_label: pd.Timestamp) -> tuple[pd.DataFrame, str]:
    path = ROOT_DIR / "app" / "data" / "demo_recent.csv"
    if path.exists():
        try:
            frame = pd.read_csv(path, parse_dates=["timestamp"])
            frame = frame.set_index("timestamp").sort_index()
            frame["status"] = "demo"
            return frame[["pm25", "status"]], "bundled measured demo sample"
        except (OSError, ValueError, KeyError) as exc:
            return placeholder_demo_pm25(now_label), f"synthetic placeholder (bundled sample unreadable: {exc})"
    return placeholder_demo_pm25(now_label), "synthetic placeholder (owner data generator has not been run)"


def load_bundled_demo_weather() -> pd.DataFrame:
    """Load weather aligned to the historical measured demo sample."""
    path = ROOT_DIR / "app" / "data" / "demo_weather.csv"
    if not path.exists():
        return empty_weather()
    frame = pd.read_csv(path, parse_dates=["timestamp"])
    frame = frame.set_index("timestamp").sort_index()
    return frame[WEATHER_COLUMNS]


def latest_valid_reading(frame: pd.DataFrame) -> tuple[pd.Timestamp | None, float | None]:
    if "pm25" not in frame:
        return None, None
    values = pd.to_numeric(frame["pm25"], errors="coerce")
    valid = values.notna() & np.isfinite(values) & (values >= 0)
    if "status" in frame:
        valid &= frame["status"].isin(["ok", "demo"])
    if not valid.any():
        return None, None
    ts = pd.Timestamp(frame.index[valid][-1])
    position = int(np.flatnonzero(valid.to_numpy())[-1])
    return ts, float(values.iloc[position])


def freshness_state(age_hours: float) -> str:
    if age_hours > 24:
        return "stale"
    if age_hours > 6:
        return "delayed"
    return "fresh"


def load_pm25_with_fallbacks(
    now_label: pd.Timestamp,
    csv_loader=None,
    direct_loader=None,
    demo_loader=load_bundled_demo_pm25,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Try the configured live CSV, an explicitly supplied optional source, then demo data."""
    errors: list[str] = []
    if csv_loader is not None:
        try:
            frame = csv_loader()
            if latest_valid_reading(frame)[0] is not None:
                return frame, {"source": "configured live PM2.5 CSV", "is_demo": False, "warnings": errors}
            errors.append("Live CSV contains no valid PM2.5 reading.")
        except Exception:  # network and malformed-response fallback boundary
            errors.append("Live CSV unavailable; showing demo data.")
    else:
        errors.append("No live PM2.5 CSV is configured; showing the historical demo sample.")
    if direct_loader is not None:
        try:
            frame = direct_loader()
            if latest_valid_reading(frame)[0] is not None:
                return frame, {"source": "optional live PM2.5 source", "is_demo": False, "warnings": errors}
            errors.append("Optional live PM2.5 source returned no valid reading.")
        except Exception:  # external failure boundary for explicitly configured providers
            errors.append("Direct AirNow unavailable.")
    else:
        errors.append("No current measured PM2.5 source is configured.")
    demo, description = demo_loader(now_label)
    return demo, {"source": description, "is_demo": True, "warnings": errors}
