"""Optional, read-only external comparison with nearby OpenAQ PM2.5 monitors.

These readings are never model inputs and are not Darussalam station truth.
"""
from __future__ import annotations

import math
import os
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from app.data_sources import parse_openmeteo_payload
from app.inference import load_live_models
from src.data.fetch_openmeteo import DARUSSALAM_LAT, DARUSSALAM_LON, HOURLY_VARS
from src.features.build_features import build_features, get_season_name

OPENAQ_API = "https://api.openaq.org/v3"
HISTORICAL_FORECAST_API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OPENAQ_RADIUS_M = 25_000  # OpenAQ's documented maximum radius.
OPENAQ_LIMIT = 1000
COMPARISON_START = "2025-01-01"
MAX_LOCATIONS_TO_INSPECT = 12
MAX_MONITOR_SITES_TO_COMPARE = 2


def get_openaq_api_key() -> str | None:
    """Read an OpenAQ key from environment or Streamlit secrets without logging it."""
    key = os.environ.get("OPENAQ_API_KEY", "").strip()
    if key:
        return key
    try:
        import streamlit as st

        key = str(st.secrets.get("OPENAQ_API_KEY", "")).strip()
        return key or None
    except Exception:  # Streamlit secrets are absent in local and test environments.
        return None


def _json_get(session: requests.Session, path: str, api_key: str, params: dict | None = None) -> dict:
    response = session.get(
        f"{OPENAQ_API}/{path.lstrip('/')}",
        headers={"X-API-Key": api_key, "Accept": "application/json"},
        params=params,
        timeout=25,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("OpenAQ returned an unexpected response")
    return payload


def _new_session() -> requests.Session:
    """Create a small retrying session for OpenAQ and Open-Meteo GET requests."""
    session = requests.Session()
    retry = Retry(total=3, connect=3, read=3, status=3, backoff_factor=1,
                  status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=frozenset({"GET"}), respect_retry_after_header=True)
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "DhakaPM25Forecaster/1.0 (optional validation)"})
    return session


def _pm25_sensor(sensor: dict) -> bool:
    parameter = sensor.get("parameter") or {}
    label = " ".join(str(parameter.get(k, "")) for k in ("name", "displayName", "description"))
    label = "".join(char for char in label.lower() if char.isalnum())
    return "pm25" in label or "particulatematter25" in label


def _sensor_unit(sensor: dict) -> str:
    parameter = sensor.get("parameter") or {}
    return str(parameter.get("units") or sensor.get("units") or "unknown")


def _sensor_start(sensor: dict) -> str | None:
    value = sensor.get("datetimeFirst") or sensor.get("datetime_first")
    if isinstance(value, dict):
        value = value.get("local") or value.get("utc")
    return str(value) if value else None


def _provider(location: dict) -> str:
    provider = location.get("provider") or location.get("owner") or "Unknown"
    if isinstance(provider, dict):
        return str(provider.get("name") or provider.get("id") or "Unknown")
    return str(provider)


def _license_names(location: dict) -> str:
    licenses = location.get("licenses") or []
    if isinstance(licenses, dict):
        licenses = [licenses]
    elif isinstance(licenses, str):
        licenses = [licenses]
    names = []
    for license_row in licenses:
        if isinstance(license_row, dict):
            name = license_row.get("name") or license_row.get("id")
        else:
            name = license_row
        if name is not None:
            names.append(str(name))
    return ", ".join(dict.fromkeys(names)) if names else "Not supplied by OpenAQ; check provider terms"


def _attribution_names(location: dict) -> str:
    entries = location.get("attributions") or []
    if isinstance(entries, dict):
        entries = [entries]
    values = []
    for entry in entries:
        if isinstance(entry, dict):
            name, url = entry.get("name"), entry.get("url")
            value = f"{name} ({url})" if name and url else (name or url)
        else:
            value = entry
        if value:
            values.append(str(value))
    return ", ".join(dict.fromkeys(values)) or "OpenAQ (source attribution not supplied)"


def _distance_km(lat: float, lon: float) -> float:
    radius = 6371.0088
    p1, p2 = math.radians(DARUSSALAM_LAT), math.radians(lat)
    dp = math.radians(lat - DARUSSALAM_LAT)
    dl = math.radians(lon - DARUSSALAM_LON)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def _location_sensors(session: requests.Session, api_key: str, location: dict) -> list[dict]:
    sensors = location.get("sensors")
    if isinstance(sensors, list) and sensors:
        return sensors
    payload = _json_get(session, f"locations/{location['id']}/sensors", api_key, {"limit": 100})
    return payload.get("results", [])


def _find_locations(session: requests.Session, api_key: str) -> list[dict]:
    found: list[dict] = []
    page = 1
    while page <= 10:
        payload = _json_get(
            session,
            "locations",
            api_key,
            {"coordinates": f"{DARUSSALAM_LAT},{DARUSSALAM_LON}", "radius": OPENAQ_RADIUS_M,
             "limit": 100, "page": page, "mobile": False},
        )
        rows = payload.get("results", [])
        found.extend(row for row in rows if isinstance(row, dict))
        if not rows or len(rows) < 100:
            break
        page += 1
    return found


def _unit_factor(unit: str) -> float | None:
    compact = unit.lower().replace("μ", "µ").replace("³", "3").replace(" ", "")
    if compact in {"µg/m3", "ug/m3", "microgram/m3", "micrograms/m3"}:
        return 1.0
    if compact in {"mg/m3", "milligram/m3", "milligrams/m3"}:
        return 1000.0
    return None


def _hourly_series(records: list[dict], unit: str) -> pd.Series:
    factor = _unit_factor(unit)
    if factor is None:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="timestamp"))
    values: dict[pd.Timestamp, float] = {}
    for record in records:
        period = record.get("period") or {}
        stamp = period.get("datetimeTo") or period.get("datetime_to") or record.get("datetime") or {}
        if isinstance(stamp, dict):
            stamp = stamp.get("local") or stamp.get("utc")
        if not stamp:
            continue
        ts = pd.Timestamp(stamp)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("Asia/Dhaka").tz_localize(None)
        value = pd.to_numeric(record.get("value"), errors="coerce")
        if pd.notna(value) and np.isfinite(float(value)) and float(value) >= 0:
            values[ts.floor("h")] = float(value) * factor
    return pd.Series(values, dtype=float, name="pm25").sort_index().rename_axis("timestamp")


def _fetch_sensor_hours(session: requests.Session, api_key: str, sensor_id: int, date_to: str) -> list[dict]:
    rows: list[dict] = []
    page = 1
    while page <= 30:
        payload = _json_get(
            session,
            f"sensors/{sensor_id}/hours",
            api_key,
            {"datetime_from": f"{COMPARISON_START}T00:00:00Z", "datetime_to": date_to,
             "limit": OPENAQ_LIMIT, "page": page},
        )
        batch = payload.get("results", [])
        rows.extend(row for row in batch if isinstance(row, dict))
        if not batch or len(batch) < OPENAQ_LIMIT:
            break
        page += 1
    return rows


def _fetch_historical_forecast_weather(session: requests.Session, start: date, end: date) -> pd.DataFrame:
    response = session.get(
        HISTORICAL_FORECAST_API,
        params={"latitude": DARUSSALAM_LAT, "longitude": DARUSSALAM_LON,
                "hourly": ",".join(HOURLY_VARS), "timezone": "Asia/Dhaka",
                "wind_speed_unit": "ms", "start_date": start.isoformat(), "end_date": end.isoformat()},
        timeout=60,
    )
    response.raise_for_status()
    return parse_openmeteo_payload(response.json())


def _compare_sensor(series: pd.Series, weather: pd.DataFrame, horizon: int, models) -> dict[str, Any] | None:
    if series.empty:
        return None
    first_issue = series.index.min() - pd.Timedelta(hours=horizon)
    last_issue = series.index.max() - pd.Timedelta(hours=horizon)
    issues = pd.date_range(first_issue, last_issue, freq="h", name="timestamp")
    weather = weather.loc[(weather.index >= issues.min() - pd.Timedelta(hours=24)) & (weather.index <= issues.max())]
    if weather.empty:
        return None
    pm = pd.DataFrame({"pm25": np.nan}, index=weather.index)
    features = build_features(pm, weather, include_targets=False).reindex(issues)
    columns = models.feature_columns
    x = features.loc[:, columns]
    point = np.asarray(models.point[horizon].predict(x), dtype=float)
    q10 = np.asarray(models.q10[horizon].predict(x), dtype=float)
    q90 = np.asarray(models.q90[horizon].predict(x), dtype=float)
    delta = models.deltas[horizon]
    low = np.maximum(0.0, np.minimum(q10 - delta, q90 + delta))
    high = np.maximum(low, q90 + delta)
    pred = np.clip(np.maximum(0.0, point), low, high)
    targets = issues + pd.Timedelta(hours=horizon)
    actual = series.reindex(targets).to_numpy(dtype=float)
    valid = np.isfinite(actual) & np.isfinite(pred)
    if not valid.any():
        return None
    actual, pred, targets = actual[valid], pred[valid], targets[valid]
    corr = float(np.corrcoef(actual, pred)[0, 1]) if len(actual) > 1 and np.std(actual) and np.std(pred) else None
    result = {"n": int(len(actual)), "correlation": corr,
              "bias_model_minus_monitor": float(np.mean(pred - actual)),
              "mae": float(np.mean(np.abs(pred - actual)))}
    seasons = np.array([get_season_name(ts.month) for ts in targets])
    result["by_season"] = {
        season: {"n": int((seasons == season).sum()),
                 "correlation": (float(np.corrcoef(actual[seasons == season], pred[seasons == season])[0, 1])
                                 if (seasons == season).sum() > 1 and np.std(actual[seasons == season]) and np.std(pred[seasons == season]) else None),
                 "bias_model_minus_monitor": float(np.mean(pred[seasons == season] - actual[seasons == season])),
                 "mae": float(np.mean(np.abs(pred[seasons == season] - actual[seasons == season])))}
        for season in ("Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon") if np.any(seasons == season)
    }
    return result


def run_openaq_comparison(api_key: str) -> dict[str, Any]:
    """Compare hourly 2025–26 data from up to two nearby PM2.5 monitor sites.

    Raises request errors for the UI to report. The API key is only sent in the
    X-API-Key header and is never added to output or error text.
    """
    today = pd.Timestamp.now(tz="UTC").date()
    with _new_session() as session:
        locations = _find_locations(session, api_key)
        nearby_locations = []
        for location in locations:
            coordinates = location.get("coordinates") or {}
            lat, lon = coordinates.get("latitude"), coordinates.get("longitude")
            if lat is None or lon is None:
                continue
            distance = _distance_km(float(lat), float(lon))
            nearby_locations.append((distance, location))
        nearby_locations.sort(key=lambda item: item[0])
        nearby_locations = nearby_locations[:MAX_LOCATIONS_TO_INSPECT]

        candidates = []
        seen_locations = set()
        for distance, location in nearby_locations:
            location_id = location.get("id")
            if location_id in seen_locations:
                continue
            for sensor in _location_sensors(session, api_key, location):
                if _pm25_sensor(sensor):
                    candidates.append((distance, location, sensor))
                    seen_locations.add(location_id)
                    break
            if len(candidates) >= MAX_MONITOR_SITES_TO_COMPARE:
                break

        output: list[dict[str, Any]] = []
        def fetch_candidate(candidate):
            distance, location, sensor = candidate
            sensor_id = sensor.get("id")
            if sensor_id is None:
                return None
            try:
                with _new_session() as sensor_session:
                    rows = _fetch_sensor_hours(sensor_session, api_key, int(sensor_id), f"{today.isoformat()}T23:59:59Z")
            except requests.RequestException:
                return None
            series = _hourly_series(rows, _sensor_unit(sensor))
            if series.empty:
                return None
            latest = series.index.max()
            return {
                "location": str(location.get("name") or f"OpenAQ location {location.get('id')}"),
                "location_id": location.get("id"), "sensor_id": int(sensor_id),
                "distance_km": round(distance, 1), "provider": _provider(location),
                "license": _license_names(location), "source_attribution": _attribution_names(location),
                "units": "µg/m³" if _unit_factor(_sensor_unit(sensor)) else _sensor_unit(sensor),
                "sensor_history_start": _sensor_start(sensor) or "Not supplied by OpenAQ",
                "first_returned_hour": series.index.min().isoformat(),
                "latest_measurement": latest.isoformat(),
                "hourly_rows_2025_2026": int(len(series)), "series": series,
            }

        # A two-worker pool keeps the API request rate modest while avoiding serial page downloads.
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as executor:
            output = [item for item in executor.map(fetch_candidate, candidates) if item is not None]
        if not output:
            return {"locations": [], "status": "no_hourly_pm25", "radius_km": OPENAQ_RADIUS_M / 1000,
                    "source_note": "No usable hourly PM2.5 history was returned for the nearest inspected PM2.5 sensors."}
        start = min(item["series"].index.min() for item in output).date()
        end = max(item["series"].index.max() for item in output).date()
        # 48h targets need weather at issue time and 24h before it: up to 72h before target.
        weather = _fetch_historical_forecast_weather(session, start - pd.Timedelta(days=3), end)
        models = load_live_models()
        for item in output:
            item["comparison"] = {f"{h}h": _compare_sensor(item["series"], weather, h, models) for h in (24, 48)}
            del item["series"]
    return {"locations": output, "status": "ok", "radius_km": OPENAQ_RADIUS_M / 1000,
            "comparison_period": f"2025-01-01 through {today.isoformat()}",
            "candidate_limit": MAX_MONITOR_SITES_TO_COMPARE,
            "locations_inspected": len(nearby_locations),
            "source_note": "OpenAQ monitors are different locations from Darussalam; this is external comparison, not station validation or a model input."}
