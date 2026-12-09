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
COMPARISON_START = "2023-01-01"
MAX_LOCATIONS_TO_INSPECT = 12
MIN_HOURLY_VALUES_TO_COMPARE = 500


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
    while page <= 60:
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


def _correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or not np.std(left) or not np.std(right):
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _metric_set(actual: np.ndarray, predicted: np.ndarray, timestamps: pd.DatetimeIndex) -> dict[str, Any]:
    keys = pd.MultiIndex.from_arrays([timestamps.month, timestamps.hour], names=["month", "hour"])
    actual_residual = actual - pd.Series(actual).groupby(keys).transform("mean").to_numpy()
    predicted_residual = predicted - pd.Series(predicted).groupby(keys).transform("mean").to_numpy()
    return {
        "mae_ug_m3": float(np.mean(np.abs(predicted - actual))),
        "bias_ug_m3": float(np.mean(predicted - actual)),
        "correlation": _correlation(actual, predicted),
        "deseasonalized_correlation": _correlation(actual_residual, predicted_residual),
    }


def _daily_block_ci(actual: np.ndarray, model: np.ndarray, baseline: np.ndarray,
                    timestamps: pd.DatetimeIndex, *, seed: int = 42, draws: int = 2000) -> list[float]:
    dates = timestamps.normalize().unique()
    groups = [np.flatnonzero(timestamps.normalize() == day) for day in dates]
    rng = np.random.default_rng(seed)
    deltas = np.empty(draws, dtype=float)
    for i in range(draws):
        selected = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        deltas[i] = np.mean(np.abs(model[selected] - actual[selected])) - np.mean(np.abs(baseline[selected] - actual[selected]))
    return [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))]


def _compare_sensor(series: pd.Series, weather: pd.DataFrame, horizon: int, models,
                    seasonal_means: dict[str, float], *, darussalam: pd.Series | None = None) -> dict[str, Any] | None:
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
    x = features.loc[:, models.feature_columns]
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
    timestamps = pd.DatetimeIndex(targets)
    seasonal = np.asarray([seasonal_means.get(f"{ts.month}-{ts.hour}", np.nan) for ts in timestamps], dtype=float)
    keep = np.isfinite(seasonal)
    actual, pred, seasonal, timestamps = actual[keep], pred[keep], seasonal[keep], timestamps[keep]
    if not len(actual):
        return None
    result = {
        "n": int(len(actual)),
        "model": _metric_set(actual, pred, timestamps),
        "seasonal_mean_baseline": _metric_set(actual, seasonal, timestamps),
        "paired_daily_block_bootstrap_95pct_ci_model_minus_baseline_mae": _daily_block_ci(actual, pred, seasonal, timestamps),
        "hours_per_month": {str(month): int((timestamps.month == month).sum()) for month in range(1, 13)},
    }
    seasons = np.array([get_season_name(ts.month) for ts in timestamps])
    result["by_season"] = {
        season: {"n": int((seasons == season).sum()), **_metric_set(actual[seasons == season], pred[seasons == season], timestamps[seasons == season])}
        for season in ("Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon") if np.any(seasons == season)
    }
    if darussalam is not None:
        overlap = pd.concat([series.rename("monitor"), darussalam.rename("darussalam")], axis=1).dropna()
        overlap = overlap.loc[(overlap.index >= "2023-01-01") & (overlap.index < "2025-01-01")]
        if len(overlap):
            diff = overlap.monitor.to_numpy() - overlap.darussalam.to_numpy()
            overlap_seasons = np.array([get_season_name(ts.month) for ts in overlap.index])
            result["darussalam_overlap_2023_2024"] = {
                "n": int(len(overlap)),
                "monitor_minus_darussalam_bias_ug_m3": float(diff.mean()),
                "mae_ug_m3": float(np.abs(diff).mean()),
                "correlation": _correlation(overlap.darussalam.to_numpy(), overlap.monitor.to_numpy()),
                "by_season": {
                    season: {"n": int((overlap_seasons == season).sum()),
                             "monitor_minus_darussalam_bias_ug_m3": float(diff[overlap_seasons == season].mean()),
                             "mae_ug_m3": float(np.abs(diff[overlap_seasons == season]).mean()),
                             "correlation": _correlation(overlap.darussalam.to_numpy()[overlap_seasons == season], overlap.monitor.to_numpy()[overlap_seasons == season])}
                    for season in ("Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon") if np.any(overlap_seasons == season)
                },
            }
    return result


def run_openaq_comparison(api_key: str) -> dict[str, Any]:
    """Precompute histories for the 12 nearest locations containing PM2.5 sensors.

    Raises request errors for the UI to report. The API key is only sent in the
    X-API-Key header and is never added to output or error text.
    """
    if not api_key or not api_key.strip():
        raise ValueError("OPENAQ_API_KEY is not configured")
    today = pd.Timestamp.now(tz="UTC").date()
    try:
        import json
        from src.config import MODELS_DIR, PROCESSED_DIR
        live_metrics = json.loads((MODELS_DIR / "live_metrics.json").read_text(encoding="utf-8"))
        seasonal_means = live_metrics["fallback_seasonal_mean_by_month_hour"]
        darussalam = pd.read_parquet(PROCESSED_DIR / "darussalam_hourly_clean.parquet")["pm25"].sort_index()
    except (OSError, ValueError, KeyError, ImportError):
        seasonal_means, darussalam = {}, None
    if not seasonal_means:
        raise RuntimeError("Train-fitted month/hour seasonal means are unavailable")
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
        for distance, location in nearby_locations:
            sensors = _location_sensors(session, api_key, location)
            pm_sensors = [sensor for sensor in sensors if _pm25_sensor(sensor)]
            if pm_sensors:
                candidates.extend((distance, location, sensor) for sensor in pm_sensors)
            else:
                candidates.append((distance, location, None))

        output: list[dict[str, Any]] = []
        def fetch_candidate(candidate):
            distance, location, sensor = candidate
            series = pd.Series(dtype=float, index=pd.DatetimeIndex([], name="timestamp"))
            fetch_error = None
            if sensor and sensor.get("id") is not None:
                try:
                    with _new_session() as sensor_session:
                        rows = _fetch_sensor_hours(sensor_session, api_key, int(sensor["id"]), f"{today.isoformat()}T23:59:59Z")
                    series = _hourly_series(rows, _sensor_unit(sensor))
                except requests.RequestException as exc:
                    fetch_error = type(exc).__name__
            latest = series.index.max() if not series.empty else None
            sensor_type = None if not sensor else (sensor.get("sensorType") or sensor.get("sensor_type") or sensor.get("type") or sensor.get("instrument"))
            if isinstance(sensor_type, dict):
                sensor_type = sensor_type.get("name") or sensor_type.get("displayName") or str(sensor_type)
            sensor_type = str(sensor_type) if sensor_type else None
            normalized_type = (sensor_type or "").lower()
            if any(token in normalized_type for token in ("low-cost", "low cost", "indicative", "purpleair")):
                sensor_class = "Low-cost / indicative"
            elif any(token in normalized_type for token in ("reference", "regulatory", "fem", "frm")):
                sensor_class = "Reference / regulatory"
            else:
                sensor_class = "Not stated by OpenAQ"
            latest_sensor_value = None if not sensor else sensor.get("datetimeLast") or sensor.get("datetime_last")
            if isinstance(latest_sensor_value, dict):
                latest_sensor_value = latest_sensor_value.get("local") or latest_sensor_value.get("utc")
            history_start = (_sensor_start(sensor) or "Not supplied by OpenAQ") if sensor else "No PM2.5 sensor identified"
            history_length_days = None
            if latest_sensor_value and history_start != "Not supplied by OpenAQ":
                try:
                    history_length_days = max(0, (pd.Timestamp(latest_sensor_value) - pd.Timestamp(history_start)).days)
                except (TypeError, ValueError):
                    history_length_days = None
            return {
                "location": str(location.get("name") or f"OpenAQ location {location.get('id')}"),
                "location_id": location.get("id"), "sensor_id": sensor.get("id") if sensor else None,
                "distance_km": round(distance, 1), "provider": _provider(location),
                "license": _license_names(location), "source_attribution": _attribution_names(location),
                "sensor_type": sensor_type or "Not stated by OpenAQ",
                "reference_or_low_cost": sensor_class,
                "units": ("µg/m³" if _unit_factor(_sensor_unit(sensor)) else _sensor_unit(sensor)) if sensor else "Not stated",
                "sensor_history_start": history_start,
                "sensor_history_length_days": history_length_days,
                "sensor_history_latest": latest_sensor_value,
                "first_returned_hour": series.index.min().isoformat() if not series.empty else None,
                "latest_measurement": latest.isoformat() if latest is not None else None,
                "hourly_values_in_query": int(len(series)),
                "query_window": f"{COMPARISON_START} through {today.isoformat()}",
                "fetch_error": fetch_error,
                "series": series,
            }

        # A two-worker pool keeps the API request rate modest while avoiding serial page downloads.
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as executor:
            output = [item for item in executor.map(fetch_candidate, candidates) if item is not None]
        if not output:
            return {"locations": [], "status": "no_locations", "radius_km": OPENAQ_RADIUS_M / 1000,
                    "source_note": "No nearby locations were returned by OpenAQ."}
        active = [item for item in output if not item["series"].empty]
        if not active:
            return {"locations": [{k: v for k, v in item.items() if k != "series"} for item in output],
                    "status": "no_hourly_pm25", "radius_km": OPENAQ_RADIUS_M / 1000,
                    "source_note": "The 12 nearest locations were inspected; no usable PM2.5 hourly history was returned."}
        start = min(item["series"].index.min() for item in active).date()
        end = max(item["series"].index.max() for item in active).date()
        # 48h targets need weather at issue time and 24h before it: up to 72h before target.
        weather = _fetch_historical_forecast_weather(session, start - pd.Timedelta(days=3), end)
        models = load_live_models()
        for item in output:
            series = item["series"]
            item["eligible_for_model_comparison"] = len(series) >= MIN_HOURLY_VALUES_TO_COMPARE
            item["comparison"] = {}
            if not series.empty and item["eligible_for_model_comparison"]:
                item["comparison"] = {f"{h}h": _compare_sensor(series, weather, h, models, seasonal_means, darussalam=darussalam) for h in (24, 48)}
            del item["series"]
    return {"locations": output, "status": "ok", "radius_km": OPENAQ_RADIUS_M / 1000,
            "comparison_period": f"{COMPARISON_START} through {today.isoformat()}",
            "candidate_limit": MAX_LOCATIONS_TO_INSPECT,
            "minimum_comparison_hours": MIN_HOURLY_VALUES_TO_COMPARE,
            "locations_inspected": len(nearby_locations),
            "weather_source": HISTORICAL_FORECAST_API,
            "source_note": "OpenAQ monitors are different locations from Darussalam; comparisons use retrospective Historical Forecast weather, not as-issued forecast runs. These are external comparisons, not Darussalam validation or model inputs."}
