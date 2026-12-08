"""Live and demo input adapters for the dashboard."""

from __future__ import annotations

from io import StringIO
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config import ROOT_DIR
from src.data.fetch_openmeteo import DARUSSALAM_LAT, DARUSSALAM_LON, HOURLY_VARS

OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_COLUMNS = ["era5_temp", "era5_rh", "era5_ws", "era5_wd", "era5_precip", "era5_pressure"]
WEATHER_API_COLUMNS = [
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
    "wind_direction_10m", "precipitation", "surface_pressure",
]


def live_csv_url() -> str | None:
    override = os.getenv("LIVE_PM25_CSV_URL")
    if override:
        return override
    try:
        import streamlit as st

        override = st.secrets.get("LIVE_PM25_CSV_URL")
    except FileNotFoundError:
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
        "past_days": 2,
        "forecast_days": 3,
    }


def fetch_openmeteo_weather(timeout: float = 12.0, retries: int = 1) -> pd.DataFrame:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = requests.get(OPENMETEO_FORECAST_URL, params=openmeteo_request_params(), timeout=timeout)
            response.raise_for_status()
            return parse_openmeteo_payload(response.json())
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(0.4 * (attempt + 1))
    assert last_error is not None
    raise last_error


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
