"""Optional, read-only external comparison with nearby OpenAQ PM2.5 monitors.

These readings are never model inputs and are not Darussalam station truth.
"""
from __future__ import annotations

import math
import os
import hashlib
import json
import random
import re
import threading
import time
import traceback
from datetime import date
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from app.data_sources import parse_openmeteo_payload
from app.inference import load_live_models
from src.data.fetch_openmeteo import DARUSSALAM_LAT, DARUSSALAM_LON, HOURLY_VARS
from src.features.build_features import build_features, get_season_name

OPENAQ_API = "https://api.openaq.org/v3"
OPENAQ_CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "cache" / "openaq"
HISTORICAL_FORECAST_API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OPENAQ_RADIUS_M = 25_000  # OpenAQ's documented maximum radius.
OPENAQ_LIMIT = 1000
OPENAQ_TIMEOUT_SECONDS = (5, 20)
OPENAQ_MAX_RETRIES = 4
OPENAQ_MIN_INTERVAL_SECONDS = 0.25
OPENAQ_RETRY_BACKOFF_SECONDS = 1.0
OPENAQ_RETRY_BACKOFF_CAP_SECONDS = 30.0
OPENAQ_RETRY_JITTER_SECONDS = 0.5
COMPARISON_START = "2023-01-01"
MAX_LOCATIONS_TO_INSPECT = 12
MIN_HOURLY_VALUES_TO_COMPARE = 500


def exception_status(exc: BaseException, *, stage: str, api_key: str | None = None) -> dict[str, Any]:
    """Return safe diagnostics: exception text redacted and traceback frames only."""
    message = str(exc)[:500]
    if api_key:
        message = message.replace(api_key, "[redacted]")
    message = re.sub(r"(?i)(x-api-key|authorization)\s*[:=]\s*[^,;\s]+", r"\1=[redacted]", message)
    message = re.sub(r"\b[A-Fa-f0-9]{32,}\b", "[redacted]", message)
    frames = traceback.extract_tb(exc.__traceback__)[-5:]
    return {
        "stage": stage,
        "error_type": type(exc).__name__,
        "message": message,
        "traceback_frames": [
            {"file": Path(frame.filename).name, "line": int(frame.lineno), "function": frame.name}
            for frame in frames
        ],
    }


def _public_locations(locations: list[dict]) -> list[dict]:
    """Drop in-memory series/dataframes from partial or complete report output."""
    public = []
    for item in locations:
        row = {key: value for key, value in item.items() if not key.startswith("_") and key not in {"series"}}
        comparisons = row.get("comparison")
        if not isinstance(comparisons, dict):
            comparisons = {}
            row["comparison"] = comparisons
        for comparison in comparisons.values():
            if isinstance(comparison, dict):
                comparison.pop("_paired_rows", None)
        public.append(row)
    return public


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


class _RequestPacer:
    """Serialize OpenAQ calls and leave a small gap between request starts."""

    def __init__(self, minimum_interval: float):
        self.minimum_interval = max(0.0, float(minimum_interval))
        self._lock = threading.Lock()
        self._last_request_at: float | None = None

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if self._last_request_at is not None:
                delay = max(0.0, self._last_request_at + self.minimum_interval - now)
                if delay:
                    time.sleep(delay)
            self._last_request_at = time.monotonic()


_OPENAQ_PACER = _RequestPacer(OPENAQ_MIN_INTERVAL_SECONDS)


def _retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            parsed = parsedate_to_datetime(value)
            now = pd.Timestamp.now(tz="UTC").to_pydatetime()
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=now.tzinfo)
            return max(0.0, (parsed - now).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def _response_from_exception(exc: requests.RequestException):
    response = getattr(exc, "response", None)
    if response is not None:
        return response
    cause = getattr(exc, "__cause__", None)
    return getattr(cause, "response", None)


def _log_request_failure(*, location: str, window: str, page: int | None,
                         status: int | None, exception_type: str | None,
                         retry_after: float | None, attempt: int, retry_cap: int) -> None:
    if status == 429:
        likely_cause = "rate_limit"
    elif status is not None and status >= 500:
        likely_cause = "server_error"
    elif exception_type and "timeout" in exception_type.lower():
        likely_cause = "timeout"
    elif exception_type and "retryerror" in exception_type.lower():
        likely_cause = "retry_exhaustion (underlying status unavailable)"
    else:
        likely_cause = "network_or_http_error"
    print(
        "[OpenAQ request failed] "
        f"location={location!r} window={window!r} page={page if page is not None else 'n/a'} "
        f"status={status if status is not None else 'n/a'} "
        f"exception={exception_type or 'n/a'} "
        f"retry_after_seconds={retry_after if retry_after is not None else 'n/a'} "
        f"likely_cause={likely_cause} attempt={attempt}/{retry_cap + 1}",
        flush=True,
    )


def _cache_file(path: str, params: dict | None) -> Path:
    cache_key = json.dumps({"path": path.lstrip("/"), "params": params or {}},
                           sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    digest = hashlib.sha256(cache_key).hexdigest()
    return OPENAQ_CACHE_DIR / f"{digest}.json"


def _write_cached_payload(cache_path: Path, payload: dict, api_key: str) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # Treat any reflected credential as unsafe: never persist that response.
    if api_key and api_key in serialized:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_suffix(".tmp")
    temp_path.write_text(serialized, encoding="utf-8")
    temp_path.replace(cache_path)


def _retry_delay(attempt: int, retry_after: float | None) -> float:
    exponential = min(OPENAQ_RETRY_BACKOFF_CAP_SECONDS,
                      OPENAQ_RETRY_BACKOFF_SECONDS * (2 ** max(0, attempt - 1)))
    backoff = exponential + random.uniform(0.0, OPENAQ_RETRY_JITTER_SECONDS)
    return max(backoff, retry_after or 0.0)


def _json_get(session: requests.Session, path: str, api_key: str, params: dict | None = None,
              *, location: str = "OpenAQ request", window: str = "metadata",
              page: int | None = None) -> dict:
    cache_path = _cache_file(path, params)
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(cached, dict):
            return cached
    except (OSError, ValueError, TypeError):
        pass

    url = f"{OPENAQ_API}/{path.lstrip('/')}"
    headers = {"X-API-Key": api_key, "Accept": "application/json"}
    for attempt in range(1, OPENAQ_MAX_RETRIES + 2):
        _OPENAQ_PACER.wait()
        try:
            response = session.get(url, headers=headers, params=params, timeout=OPENAQ_TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            response = _response_from_exception(exc)
            status = getattr(response, "status_code", None)
            retry_after = _retry_after_seconds(getattr(response, "headers", {}).get("Retry-After")) if response else None
            _log_request_failure(location=location, window=window, page=page, status=status,
                                 exception_type=type(exc).__name__, retry_after=retry_after,
                                 attempt=attempt, retry_cap=OPENAQ_MAX_RETRIES)
            if attempt > OPENAQ_MAX_RETRIES:
                raise
            time.sleep(_retry_delay(attempt, retry_after))
            continue

        status = int(response.status_code)
        if status >= 400:
            retry_after = _retry_after_seconds(response.headers.get("Retry-After"))
            retryable = status == 429 or status == 408 or status >= 500
            _log_request_failure(location=location, window=window, page=page, status=status,
                                 exception_type=None, retry_after=retry_after,
                                 attempt=attempt, retry_cap=OPENAQ_MAX_RETRIES)
            if retryable and attempt <= OPENAQ_MAX_RETRIES:
                time.sleep(_retry_delay(attempt, retry_after))
                continue
            response.raise_for_status()

        try:
            payload = response.json()
        except ValueError as exc:
            _log_request_failure(location=location, window=window, page=page, status=status,
                                 exception_type=type(exc).__name__, retry_after=None,
                                 attempt=attempt, retry_cap=OPENAQ_MAX_RETRIES)
            raise ValueError("OpenAQ returned invalid JSON") from None
        if not isinstance(payload, dict):
            raise ValueError("OpenAQ returned an unexpected response")
        try:
            _write_cached_payload(cache_path, payload, api_key)
        except OSError as exc:
            print(f"[OpenAQ cache warning] exception={type(exc).__name__}; response was not cached", flush=True)
        return payload
    raise RuntimeError("OpenAQ retry loop ended unexpectedly")


def _new_session() -> requests.Session:
    """Create a pooled session; OpenAQ retries are managed in _json_get for safe logging."""
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=0, pool_connections=4, pool_maxsize=4)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "DhakaPM25Forecaster/1.0 (optional validation)"})
    return session


def _pm25_sensor(sensor: dict) -> bool:
    if not isinstance(sensor, dict):
        return False
    parameter = sensor.get("parameter") or {}
    if not isinstance(parameter, dict):
        parameter = {}
    label = " ".join(str(parameter.get(k, "")) for k in ("name", "displayName", "description"))
    label = "".join(char for char in label.lower() if char.isalnum())
    return "pm25" in label or "particulatematter25" in label


def _sensor_unit(sensor: dict) -> str:
    if not isinstance(sensor, dict):
        return "unknown"
    parameter = sensor.get("parameter") or {}
    if not isinstance(parameter, dict):
        parameter = {}
    return str(parameter.get("units") or sensor.get("units") or "unknown")


def _sensor_start(sensor: dict) -> str | None:
    if not isinstance(sensor, dict):
        return None
    value = sensor.get("datetimeFirst") or sensor.get("datetime_first")
    if isinstance(value, dict):
        value = value.get("local") or value.get("utc")
    return str(value) if value else None


def _sensor_datetime(sensor: dict, field: str) -> str | None:
    if not isinstance(sensor, dict):
        return None
    value = sensor.get(field) or sensor.get(field[0].lower() + field[1:])
    if isinstance(value, dict):
        return value.get("local") or value.get("utc")
    return str(value) if value else None


def _sensor_detail(session: requests.Session, api_key: str, sensor_id: int,
                   *, location: str = "OpenAQ sensor") -> dict:
    payload = _json_get(session, f"sensors/{sensor_id}", api_key,
                        location=location, window="sensor metadata")
    if not isinstance(payload, dict):
        return {}
    results = payload.get("results") or []
    if isinstance(results, list) and results and isinstance(results[0], dict):
        return results[0]
    if isinstance(payload.get("result"), dict):
        return payload["result"]
    return {}


def _provider(location: dict) -> str:
    if not isinstance(location, dict):
        return "Unknown"
    provider = location.get("provider") or location.get("owner") or "Unknown"
    if isinstance(provider, dict):
        return str(provider.get("name") or provider.get("id") or "Unknown")
    return str(provider)


def _license_names(location: dict) -> str:
    if not isinstance(location, dict):
        return "Not supplied by OpenAQ; check provider terms"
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
    if not isinstance(location, dict):
        return "OpenAQ (source attribution not supplied)"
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
    if not isinstance(location, dict):
        return []
    sensors = location.get("sensors")
    if isinstance(sensors, list) and sensors:
        return sensors
    payload = _json_get(session, f"locations/{location['id']}/sensors", api_key, {"limit": 100},
                        location=str(location.get("name") or location.get("id")),
                        window="sensor discovery")
    if not isinstance(payload, dict):
        return []
    results = payload.get("results", [])
    return results if isinstance(results, list) else []


def _find_locations(session: requests.Session, api_key: str) -> list[dict]:
    found: list[dict] = []
    page = 1
    while page <= 10:
        try:
            payload = _json_get(
                session,
                "locations",
                api_key,
                {"coordinates": f"{DARUSSALAM_LAT},{DARUSSALAM_LON}", "radius": OPENAQ_RADIUS_M,
                 "limit": 100, "page": page, "mobile": False},
                location="nearby-location search", window="within 25 km", page=page,
            )
        except (requests.RequestException, ValueError):
            # Continue with any locations already found; one failed discovery page is local failure.
            break
        rows = payload.get("results", []) if isinstance(payload, dict) else []
        if not isinstance(rows, list):
            rows = []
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
        if not isinstance(record, dict):
            continue
        period = record.get("period") or {}
        if not isinstance(period, dict):
            period = {}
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
    index = pd.DatetimeIndex(values.keys(), name="timestamp")
    return pd.Series(list(values.values()), index=index, dtype=float, name="pm25").sort_index()


def _fetch_sensor_hours(session: requests.Session, api_key: str, sensor_id: int, date_to: str,
                        *, location: str = "OpenAQ monitor", location_number: int = 0,
                        location_total: int = 0, started_at: float | None = None,
                        unit: str = "µg/m³") -> tuple[list[dict], dict]:
    rows: list[dict] = []
    page_audits = []
    found_by_year = {}
    fallback_years = []
    run_started = started_at if started_at is not None else time.monotonic()
    start_year = int(COMPARISON_START[:4])
    end_year = int(date_to[:4])
    location_label = " ".join(str(location).split())[:120]

    def fetch_window(start: str, end: str, year: int, kind: str,
                     prior_rows: list[dict] | None = None) -> tuple[list[dict], int | None, int, str | None, bool]:
        window_rows: list[dict] = []
        cumulative_rows = rows if prior_rows is None else prior_rows
        raw_found: int | None = None
        raw_count = 0
        error_type: str | None = None
        timed_out = False
        page = 1
        window_label = f"{start[:10]}..{end[:10]} ({kind})"
        while True:
            requested_limit = OPENAQ_LIMIT
            current_hours = len(_hourly_series(cumulative_rows + window_rows, unit))
            print(
                f"[OpenAQ progress] location {location_number}/{location_total} {location_label!r} "
                f"window={window_label!r} page={page} cumulative_hours={current_hours} "
                f"elapsed_seconds={time.monotonic() - run_started:.1f}", flush=True,
            )
            payload = None
            try:
                payload = _json_get(
                    session,
                    f"sensors/{sensor_id}/hours",
                    api_key,
                    {"datetime_from": start, "datetime_to": end,
                     "limit": requested_limit, "page": page},
                    location=location_label, window=window_label, page=page,
                )
            except (requests.RequestException, ValueError) as exc:
                error_type = type(exc).__name__
                timed_out = isinstance(exc, requests.Timeout)
                page_audits.append({"year": year, "window": window_label, "window_kind": kind,
                                    "page": page, "requested_limit": requested_limit,
                                    "response_limit": None, "returned": 0, "total_found": None,
                                    "error_type": error_type,
                                    "error": exception_status(exc, stage="location_fetch", api_key=api_key)})
                break
            if not isinstance(payload, dict):
                payload = {}
            batch = [item for item in payload.get("results", []) if isinstance(item, dict)] if isinstance(payload.get("results", []), list) else []
            meta = payload.get("meta") or {}
            if not isinstance(meta, dict):
                meta = {}
            raw_total = meta.get("found")
            try:
                found = int(raw_total) if raw_total is not None else None
            except (TypeError, ValueError):
                found = None
            if found is not None:
                raw_found = found
            raw_count += len(batch)
            window_rows.extend(batch)
            page_audits.append({"year": year, "window": window_label, "window_kind": kind,
                                "page": page, "requested_limit": requested_limit,
                                "response_limit": meta.get("limit"), "returned": len(batch),
                                "total_found": found})
            current_hours = len(_hourly_series(cumulative_rows + window_rows, unit))
            print(
                f"[OpenAQ progress] location {location_number}/{location_total} {location_label!r} "
                f"window={window_label!r} page={page} cumulative_hours={current_hours} "
                f"elapsed_seconds={time.monotonic() - run_started:.1f} received={len(batch)}",
                flush=True,
            )
            if not batch:
                break
            if raw_found is not None:
                if page * requested_limit >= raw_found:
                    break
            elif len(batch) < requested_limit:
                break
            page += 1
        return window_rows, raw_found, raw_count, error_type, timed_out

    for year in range(start_year, end_year + 1):
        year_from = f"{year}-01-01T00:00:00Z"
        year_to = f"{year}-12-31T23:59:59Z" if year < end_year else date_to
        annual_rows, annual_found, annual_count, annual_error, annual_timeout = fetch_window(
            year_from, year_to, year, "annual", prior_rows=rows)
        year_rows = annual_count
        year_found = annual_found
        year_error = annual_error
        fallback_used = False

        if annual_timeout:
            # A timed-out year can still be usefully retrieved in smaller date ranges.
            fallback_used = True
            fallback_years.append(year)
            annual_rows = []
            year_rows = 0
            month_found_values = []
            year_error = None
            start_period = pd.Period(f"{year}-01", freq="M")
            end_period = pd.Period(f"{year}-12", freq="M") if year < end_year else pd.Timestamp(date_to[:10]).to_period("M")
            for month in pd.period_range(start_period, end_period, freq="M"):
                month_start = f"{month.start_time.strftime('%Y-%m-%d')}T00:00:00Z"
                month_end_date = min(month.end_time.date(), pd.Timestamp(date_to[:10]).date()) if year == end_year else month.end_time.date()
                month_end = f"{month_end_date.isoformat()}T23:59:59Z"
                month_rows, month_found, month_count, month_error, _ = fetch_window(
                    month_start, month_end, year, "monthly-fallback", prior_rows=rows + annual_rows)
                annual_rows.extend(month_rows)
                year_rows += month_count
                month_found_values.append(month_found)
                if month_error:
                    year_error = month_error
            year_found = sum(month_found_values) if all(value is not None for value in month_found_values) else None

        rows.extend(annual_rows)
        found_by_year[str(year)] = {
            "total_found": year_found,
            "rows_received": year_rows,
            "truncated": year_found is not None and year_rows < year_found,
            "incomplete": year_error is not None,
            "error_type": year_error,
            "monthly_fallback_used": fallback_used,
        }
    # Don't silently discard rows if an upstream overlap occurs at year edges.
    unique = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        period = row.get("period") or {}
        if not isinstance(period, dict):
            period = {}
        stamp = period.get("datetimeTo") or period.get("datetime_to") or row.get("datetime") or {}
        if isinstance(stamp, dict):
            stamp = stamp.get("utc") or stamp.get("local")
        unique[str(stamp)] = row
    rows = list(unique.values())
    truncated = any(value["truncated"] for value in found_by_year.values())
    return rows, {
        "requested_limit_per_page": OPENAQ_LIMIT,
        "pages_requested": len(page_audits),
        "pages": page_audits,
        "reported_total_found_by_year": found_by_year,
        "reported_total_found": sum(v["total_found"] or 0 for v in found_by_year.values()) if all(v["total_found"] is not None for v in found_by_year.values()) else None,
        "rows_received_before_deduplication": sum(v["rows_received"] for v in found_by_year.values()),
        "unique_timestamp_rows": len(rows),
        "truncated": truncated,
        "incomplete": any(value["incomplete"] for value in found_by_year.values()),
        "incomplete_years": [
            {"year": year, "error_type": value["error_type"]}
            for year, value in found_by_year.items() if value["incomplete"]
        ],
        "monthly_fallback_years": fallback_years,
        "page_cap_reached": False,
    }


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
    deseasonalized_corr = _correlation(actual_residual, predicted_residual)
    if np.allclose(predicted_residual, 0.0, atol=1e-10):
        deseasonalized_corr = None
    return {
        "mae_ug_m3": float(np.mean(np.abs(predicted - actual))),
        "bias_ug_m3": float(np.mean(predicted - actual)),
        "correlation": _correlation(actual, predicted),
        "deseasonalized_correlation": deseasonalized_corr,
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


def _clustered_day_ci(frame: pd.DataFrame, *, seed: int = 42, draws: int = 2000) -> list[float]:
    """Bootstrap calendar-day clusters, keeping all monitors on each sampled day together."""
    days = pd.DatetimeIndex(frame.index).normalize().unique()
    groups = [np.flatnonzero(pd.DatetimeIndex(frame.index).normalize() == day) for day in days]
    rng = np.random.default_rng(seed)
    delta = np.empty(draws, dtype=float)
    actual = frame["actual"].to_numpy(dtype=float)
    model = frame["model"].to_numpy(dtype=float)
    baseline = frame["baseline"].to_numpy(dtype=float)
    for i in range(draws):
        picked = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        delta[i] = np.mean(np.abs(model[picked] - actual[picked])) - np.mean(np.abs(baseline[picked] - actual[picked]))
    return [float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))]


def _pooled_and_spatial(locations: list[dict]) -> tuple[dict, dict]:
    pooled, pairwise = {}, {}
    for horizon in ("24h", "48h"):
        frames, series_by_name = [], {}
        for location in locations:
            if not isinstance(location, dict):
                continue
            comparisons = location.get("comparison")
            comparison = comparisons.get(horizon) if isinstance(comparisons, dict) else None
            paired = comparison.get("_paired_rows") if isinstance(comparison, dict) else None
            series = location.get("_series")
            if isinstance(paired, pd.DataFrame) and len(paired):
                part = paired.copy()
                part["monitor"] = str(location.get("location") or "Unknown monitor")
                frames.append(part)
            if isinstance(series, pd.Series) and not series.empty:
                series_by_name[str(location.get("location") or "Unknown monitor")] = series
        if frames:
            combined = pd.concat(frames).sort_index()
            season_labels = np.array([get_season_name(int(month)) for month in combined.index.month])
            by_season = {}
            coverage_by_season = {}
            for season in ("Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"):
                season_mask = season_labels == season
                season_frame = combined.loc[season_mask]
                season_monitors = int(season_frame["monitor"].nunique())
                coverage_by_season[season] = {
                    "n_monitor_hours": int(len(season_frame)),
                    "n_monitors": season_monitors,
                    "eligible_for_pooled_ci": len(season_frame) >= 300 and season_monitors >= 2,
                }
                if len(season_frame) < 300 or season_frame["monitor"].nunique() < 2:
                    continue
                by_season[season] = {
                    "n_monitor_hours": int(len(season_frame)),
                    "n_monitors": int(season_frame["monitor"].nunique()),
                    "model": _metric_set(season_frame.actual.to_numpy(), season_frame.model.to_numpy(),
                                         pd.DatetimeIndex(season_frame.index)),
                    "seasonal_mean_baseline": _metric_set(
                        season_frame.actual.to_numpy(), season_frame.baseline.to_numpy(),
                        pd.DatetimeIndex(season_frame.index)),
                    "paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae": _clustered_day_ci(season_frame),
                }
            pooled[horizon] = {
                "n_monitor_hours": int(len(combined)),
                "n_monitors": int(combined["monitor"].nunique()),
                "months_covered": sorted(int(m) for m in combined.index.month.unique()),
                "model": _metric_set(combined.actual.to_numpy(), combined.model.to_numpy(), pd.DatetimeIndex(combined.index)),
                "seasonal_mean_baseline": _metric_set(combined.actual.to_numpy(), combined.baseline.to_numpy(), pd.DatetimeIndex(combined.index)),
                "paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae": _clustered_day_ci(combined),
                "by_season": by_season,
                "coverage_by_season": coverage_by_season,
            }
        comparisons = []
        shared_window_means = []
        names = list(series_by_name)
        for i, left_name in enumerate(names):
            for right_name in names[i + 1:]:
                pair = pd.concat([series_by_name[left_name].rename("left"), series_by_name[right_name].rename("right")], axis=1).dropna()
                if len(pair) < 100:
                    continue
                a, b = pair.left.to_numpy(dtype=float), pair.right.to_numpy(dtype=float)
                correlations = _correlation(a, b)
                left_mean, right_mean = float(np.mean(a)), float(np.mean(b))
                shared_window_means.extend([
                    {"monitor": left_name, "paired_with": right_name,
                     "shared_hours": int(len(pair)), "mean_pm25_ug_m3": left_mean},
                    {"monitor": right_name, "paired_with": left_name,
                     "shared_hours": int(len(pair)), "mean_pm25_ug_m3": right_mean},
                ])
                comparisons.append({
                    "monitor_a": left_name, "monitor_b": right_name,
                    "shared_hours": int(len(pair)),
                    "first_shared_hour": pair.index.min().isoformat(), "last_shared_hour": pair.index.max().isoformat(),
                    "monitor_a_mean_on_shared_hours_ug_m3": left_mean,
                    "monitor_b_mean_on_shared_hours_ug_m3": right_mean,
                    "mean_difference_a_minus_b_ug_m3": float(np.mean(a - b)),
                    "mae_difference_ug_m3": float(np.mean(np.abs(a - b))),
                    "correlation": correlations,
                })
        compared_names = {row[name_key] for row in comparisons for name_key in ("monitor_a", "monitor_b")}
        all_monitor_indices = [set(series_by_name[name].index) for name in compared_names]
        shared_all = sorted(set.intersection(*all_monitor_indices)) if all_monitor_indices else []
        common_monitor_means = {
            name: float(series_by_name[name].reindex(shared_all).mean()) for name in sorted(compared_names)
        } if len(shared_all) >= 100 else {}
        paired_mean_values = list(common_monitor_means.values()) or [row["mean_pm25_ug_m3"] for row in shared_window_means]
        shared_hour_counts = [int(row["shared_hours"]) for row in comparisons]
        shared_mean_spread = ({
            "basis": "hours shared by every compared monitor" if shared_all else "pair-specific shared-hour windows",
            "number_of_monitors": len({row["monitor"] for row in shared_window_means}),
            "qualifying_pair_count": len(comparisons),
            "minimum_shared_hours": min(shared_hour_counts) if shared_hour_counts else None,
            "maximum_shared_hours": max(shared_hour_counts) if shared_hour_counts else None,
            "minimum_monitor_mean_ug_m3": float(min(paired_mean_values)),
            "maximum_monitor_mean_ug_m3": float(max(paired_mean_values)),
            "range_ug_m3": float(max(paired_mean_values) - min(paired_mean_values)),
            "monitor_means_on_common_hours_ug_m3": common_monitor_means,
            "pairwise_monitor_means": shared_window_means,
        } if paired_mean_values else None)
        pairwise[horizon] = {
            "monitor_pairs": comparisons,
            "common_all_monitor_hours": len(shared_all),
            "minimum_shared_hours_for_pair": 100,
            "pairwise_monitor_mean_spread": shared_mean_spread,
            "interpretation": "Monitors with no pair sharing at least 100 hours are excluded. When possible, monitor means and their spread use hours shared by all included monitors; otherwise the displayed range spans pair-specific shared-hour windows. A single-monitor absolute model bias is not informative because each monitor is a different site and the model is not fitted to that site's measurements.",
        }
    return pooled, pairwise


def _network_label(location_name: str) -> str | None:
    """Return the two provider/network groups used in the external comparison."""
    normalized = " ".join(str(location_name).lower().split())
    if "smart air bangladesh" in normalized:
        return "Smart Air Bangladesh"
    if "dphi-c2ahr unit" in normalized:
        return "AirGradient · DPHI-C2AHR"
    return None


def _network_group_results(output: list[dict], spatial: dict) -> dict:
    """Pool eligible sensor rows by network while keeping calendar days as clusters."""
    result: dict[str, dict] = {}
    network_a, network_b = "AirGradient · DPHI-C2AHR", "Smart Air Bangladesh"
    for horizon in ("24h", "48h"):
        groups: dict[str, list[tuple[str, pd.DataFrame]]] = {network_a: [], network_b: []}
        for item in output:
            label = _network_label(item.get("location", ""))
            comparison = (item.get("comparison") or {}).get(horizon) or {}
            rows = comparison.get("_paired_rows")
            if label in groups and isinstance(rows, pd.DataFrame) and not rows.empty:
                groups[label].append((str(item.get("location", "")), rows))

        horizon_result = {}
        for label, members in groups.items():
            if not members:
                continue
            frame = pd.concat([rows for _, rows in members], axis=0).sort_index(kind="stable")
            actual = frame["actual"].to_numpy(dtype=float)
            model = frame["model"].to_numpy(dtype=float)
            baseline = frame["baseline"].to_numpy(dtype=float)
            timestamps = pd.DatetimeIndex(frame.index)
            model_mae = float(np.mean(np.abs(model - actual)))
            baseline_mae = float(np.mean(np.abs(baseline - actual)))
            horizon_result[label] = {
                "n_monitor_hours": int(len(frame)),
                "n_monitors": len(members),
                "model_mae_ug_m3": model_mae,
                "seasonal_mean_mae_ug_m3": baseline_mae,
                "mae_difference_model_minus_baseline_ug_m3": model_mae - baseline_mae,
                "paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae": _daily_block_ci(
                    actual, model, baseline, timestamps
                ),
            }

        pair_rows = []
        weighted = {network_a: [0.0, 0], network_b: [0.0, 0]}
        for pair in (spatial.get(horizon) or {}).get("monitor_pairs", []):
            a_name, b_name = str(pair.get("monitor_a", "")), str(pair.get("monitor_b", ""))
            a_network, b_network = _network_label(a_name), _network_label(b_name)
            if {a_network, b_network} != {network_a, network_b}:
                continue
            if a_network == network_a:
                left_name, right_name = a_name, b_name
                left_mean = pair["monitor_a_mean_on_shared_hours_ug_m3"]
                right_mean = pair["monitor_b_mean_on_shared_hours_ug_m3"]
            else:
                left_name, right_name = b_name, a_name
                left_mean = pair["monitor_b_mean_on_shared_hours_ug_m3"]
                right_mean = pair["monitor_a_mean_on_shared_hours_ug_m3"]
            shared = int(pair["shared_hours"])
            left_mean, right_mean = float(left_mean), float(right_mean)
            weighted[network_a][0] += shared * left_mean
            weighted[network_a][1] += shared
            weighted[network_b][0] += shared * right_mean
            weighted[network_b][1] += shared
            pair_rows.append({
                "monitor_a": left_name, "network_a": network_a,
                "monitor_b": right_name, "network_b": network_b,
                "shared_hours": shared,
                "monitor_a_mean_on_shared_hours_ug_m3": left_mean,
                "monitor_b_mean_on_shared_hours_ug_m3": right_mean,
                "monitor_a_to_b_mean_ratio": left_mean / right_mean if right_mean else None,
                "mean_difference_a_minus_b_ug_m3": left_mean - right_mean,
                "correlation": pair.get("correlation"),
            })
        if all(weighted[label][1] for label in weighted):
            mean_a = weighted[network_a][0] / weighted[network_a][1]
            mean_b = weighted[network_b][0] / weighted[network_b][1]
            level_comparison = {
                "basis": "cross-network pair-specific shared hours, weighted by hours; each monitor may appear in multiple pairs",
                "cross_network_pair_count": len(pair_rows),
                "pair_hours_weighted": int(weighted[network_a][1]),
                "network_a": network_a, "network_a_mean_ug_m3": mean_a,
                "network_b": network_b, "network_b_mean_ug_m3": mean_b,
                "network_a_to_b_mean_ratio": mean_a / mean_b if mean_b else None,
                "network_a_minus_b_mean_gap_ug_m3": mean_a - mean_b,
                "pairwise_monitor_means_on_shared_hours": pair_rows,
            }
        else:
            level_comparison = None
        result[horizon] = {"networks": horizon_result, "matched_network_levels": level_comparison}
    return result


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
        "months_covered": sorted(int(month) for month in np.unique(timestamps.month)),
    }
    result["_paired_rows"] = pd.DataFrame({"actual": actual, "model": pred, "baseline": seasonal}, index=timestamps)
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


def _assemble_report(output: list[dict], session: requests.Session, today: date,
                     seasonal_means: dict[str, float], darussalam: pd.Series | None,
                     locations_inspected: int, location_errors: list[dict]) -> dict[str, Any]:
    if not output:
        return {"locations": [], "status": "failed" if location_errors else "no_locations",
                "status_block": {"location_errors": location_errors},
                "radius_km": OPENAQ_RADIUS_M / 1000,
                "source_note": "No nearby locations were returned by OpenAQ."}
    active = [item for item in output if isinstance(item.get("series"), pd.Series) and not item["series"].empty]
    if not active:
        status = "partial" if location_errors or any((item.get("pagination") or {}).get("incomplete") for item in output) else "ok"
        return {"locations": _public_locations(output), "status": status,
                "status_block": {"location_errors": location_errors},
                "radius_km": OPENAQ_RADIUS_M / 1000,
                "source_note": "The inspected locations returned no usable hourly PM2.5 history."}
    start = min(item["series"].index.min() for item in active).date()
    end = max(item["series"].index.max() for item in active).date()
    weather = _fetch_historical_forecast_weather(session, start - pd.Timedelta(days=3), end)
    models = load_live_models()
    for item in output:
        series = item.get("series")
        if not isinstance(series, pd.Series):
            series = pd.Series(dtype=float)
            item["series"] = series
        item["eligible_for_model_comparison"] = len(series) >= MIN_HOURLY_VALUES_TO_COMPARE
        item["comparison"] = {}
        item["_series"] = series
        if not series.empty and item["eligible_for_model_comparison"]:
            item["comparison"] = {
                f"{h}h": _compare_sensor(series, weather, h, models, seasonal_means, darussalam=darussalam)
                for h in (24, 48)
            }
    pooled, spatial = _pooled_and_spatial(output)
    network_results = _network_group_results(output, spatial)
    public = _public_locations(output)
    first_data_dates = [item["first_returned_hour"] for item in output if item.get("first_returned_hour")]
    last_data_dates = [item["latest_measurement"] for item in output if item.get("latest_measurement")]
    partial = bool(location_errors) or any((item.get("pagination") or {}).get("incomplete") for item in output)
    return {
        "locations": public, "status": "partial" if partial else "ok",
        "status_block": {"location_errors": location_errors},
        "radius_km": OPENAQ_RADIUS_M / 1000,
        "comparison_period": f"{COMPARISON_START} through {today.isoformat()}",
        "candidate_limit": MAX_LOCATIONS_TO_INSPECT,
        "minimum_comparison_hours": MIN_HOURLY_VALUES_TO_COMPARE,
        "locations_inspected": locations_inspected,
        "weather_source": HISTORICAL_FORECAST_API,
        "coverage_audit": {
            "window_start": COMPARISON_START, "window_end": today.isoformat(),
            "pagination_limit": OPENAQ_LIMIT,
            "query_strategy": "Split into calendar-year requests, page until OpenAQ meta.found is exhausted; if found is absent, continue until an empty/short page.",
            "first_returned_measurement": min(first_data_dates) if first_data_dates else None,
            "last_returned_measurement": max(last_data_dates) if last_data_dates else None,
            "any_monitor_truncated": any((loc.get("pagination") or {}).get("truncated", False) for loc in output),
            "any_monitor_incomplete": any((loc.get("pagination") or {}).get("incomplete", False) for loc in output),
        },
        "pooled_results": pooled, "spatial_offset_analysis": spatial,
        "network_group_results": network_results,
        "direct_darussalam_2023_2024_available": any(
            bool((loc.get("comparison") or {}).get(h, {}).get("darussalam_overlap_2023_2024"))
            for loc in output for h in ("24h", "48h")
        ),
        "source_note": "OpenAQ monitors are different locations from Darussalam; comparisons use retrospective Historical Forecast weather, not as-issued forecast runs. These are external comparisons, not Darussalam validation or model inputs. Dates and per-year pages are audited from OpenAQ sensor metadata and response meta.found.",
    }


def run_openaq_comparison(api_key: str, *, today_override: date | None = None) -> dict[str, Any]:
    """Precompute histories for the 12 nearest locations containing PM2.5 sensors.

    Raises request errors for the UI to report. The API key is only sent in the
    X-API-Key header and is never added to output or error text.
    """
    if not api_key or not api_key.strip():
        raise ValueError("OPENAQ_API_KEY is not configured")
    today = today_override or pd.Timestamp.now(tz="UTC").date()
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
    run_started = time.monotonic()
    with _new_session() as session:
        locations = _find_locations(session, api_key)
        nearby_locations = []
        for location in locations:
            coordinates = location.get("coordinates") or {}
            if not isinstance(coordinates, dict):
                coordinates = {}
            lat, lon = coordinates.get("latitude"), coordinates.get("longitude")
            if lat is None or lon is None:
                continue
            distance = _distance_km(float(lat), float(lon))
            nearby_locations.append((distance, location))
        nearby_locations.sort(key=lambda item: item[0])
        nearby_locations = nearby_locations[:MAX_LOCATIONS_TO_INSPECT]

        candidates = []
        for distance, location in nearby_locations:
            try:
                sensors = _location_sensors(session, api_key, location)
            except (requests.RequestException, ValueError) as exc:
                candidates.append((distance, location, {"_request_error": type(exc).__name__,
                                                        "_error": exception_status(exc, stage="location_fetch", api_key=api_key)}))
                continue
            pm_sensors = [sensor for sensor in sensors if _pm25_sensor(sensor)]
            if pm_sensors:
                candidates.extend((distance, location, sensor) for sensor in pm_sensors)
            else:
                candidates.append((distance, location, None))

        output: list[dict[str, Any]] = []
        location_errors: list[dict[str, Any]] = []
        def fetch_candidate(candidate_with_index):
            candidate_index, candidate = candidate_with_index
            distance, location, sensor = candidate
            series = pd.Series(dtype=float, index=pd.DatetimeIndex([], name="timestamp"))
            fetch_error = sensor.get("_request_error") if sensor else None
            pagination = {"requested_limit_per_page": OPENAQ_LIMIT, "pages_requested": 0,
                         "pages": [], "reported_total_found_by_year": {},
                         "reported_total_found": None, "rows_received_before_deduplication": 0,
                         "unique_timestamp_rows": 0, "truncated": False, "incomplete": False,
                         "incomplete_years": [], "page_cap_reached": False}
            sensor_detail = {}
            if fetch_error:
                pagination.update({"incomplete": True, "failure_reason": f"sensor discovery request failed: {fetch_error}"})
                if isinstance(sensor, dict) and sensor.get("_error"):
                    pagination["failure"] = sensor["_error"]
            if sensor and sensor.get("id") is not None:
                try:
                    with _new_session() as sensor_session:
                        location_name = str(location.get("name") or location.get("id"))
                        sensor_detail = _sensor_detail(sensor_session, api_key, int(sensor["id"]), location=location_name)
                        # Prefer the complete sensor record for date coverage, type and instrument metadata.
                        enriched_sensor = dict(sensor_detail)
                        enriched_sensor.update({k: v for k, v in sensor.items() if v not in (None, "", [], {})})
                        sensor = enriched_sensor
                        rows, pagination = _fetch_sensor_hours(
                            sensor_session, api_key, int(sensor["id"]), f"{today.isoformat()}T23:59:59Z",
                            location=location_name, location_number=candidate_index,
                            location_total=len(candidates), started_at=run_started,
                            unit=_sensor_unit(sensor),
                        )
                    series = _hourly_series(rows, _sensor_unit(sensor))
                except (requests.RequestException, ValueError) as exc:
                    fetch_error = type(exc).__name__
                    pagination["incomplete"] = True
                    pagination["failure_reason"] = fetch_error
                    pagination["failure"] = exception_status(exc, stage="location_fetch", api_key=api_key)
            elif not sensor:
                pagination["failure_reason"] = "No PM2.5 sensor identified"
                pagination["found_total_reason"] = "No PM2.5 sensor was identified, so no hourly endpoint was queried"
            elif sensor.get("_request_error"):
                pagination["found_total_reason"] = "Sensor discovery request failed; no hourly endpoint was queried"
            if pagination.get("incomplete"):
                failed_years = pagination.get("incomplete_years", [])
                fetch_error = "; ".join(
                    f"{failed.get('year')}: {failed.get('error_type')}" for failed in failed_years
                ) or fetch_error
            month_counts = {}
            if sensor and sensor.get("id") is not None:
                year_audit = pagination.get("reported_total_found_by_year", {})
                for month in pd.period_range(COMPARISON_START, today.isoformat(), freq="M"):
                    year_key = str(month.year)
                    status = year_audit.get(year_key)
                    if status is None or status.get("incomplete"):
                        month_counts[str(month)] = None
                    else:
                        month_counts[str(month)] = int(((series.index.year == month.year) &
                                                        (series.index.month == month.month)).sum())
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
            elif _provider(location).lower() == "airgradient":
                sensor_class = "Indicative / low-cost provider; exact model not stated by OpenAQ"
            else:
                sensor_class = "Not stated by OpenAQ"
            latest_sensor_value = None if not sensor else _sensor_datetime(sensor, "datetimeLast")
            history_start_value = _sensor_datetime(sensor, "datetimeFirst") if sensor else None
            history_latest_value = latest_sensor_value
            history_start = history_start_value or "Not supplied by OpenAQ" if sensor else "No PM2.5 sensor identified"
            missing_start_reason = None
            missing_latest_reason = None
            if not sensor:
                missing_start_reason = missing_latest_reason = "No PM2.5 sensor identified"
            elif sensor.get("_request_error"):
                missing_start_reason = missing_latest_reason = f"Sensor discovery request failed: {sensor['_request_error']}"
            elif not history_start_value:
                missing_start_reason = "OpenAQ sensor detail did not include datetimeFirst"
            if sensor and not history_latest_value:
                missing_latest_reason = "OpenAQ sensor detail did not include datetimeLast"
            history_length_days = None
            if latest_sensor_value and history_start_value:
                try:
                    history_length_days = max(0, (pd.Timestamp(latest_sensor_value) - pd.Timestamp(history_start_value)).days)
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
                "sensor_history_first": history_start_value,
                "sensor_history_first_reason": missing_start_reason,
                "sensor_history_latest_reason": missing_latest_reason,
                "first_returned_hour": series.index.min().isoformat() if not series.empty else None,
                "latest_measurement": latest.isoformat() if latest is not None else None,
                "hourly_values_in_query": int(len(series)),
                "hours_per_month": month_counts,
                "pagination": pagination,
                "pagination_incomplete": bool(pagination.get("incomplete")),
                "query_window": f"{COMPARISON_START} through {today.isoformat()}",
                "fetch_error": fetch_error,
                "series": series,
            }

        # Keep at most two workers; _OPENAQ_PACER serializes their request starts.
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=2) as executor:
            submitted = {
                executor.submit(fetch_candidate, (index, candidate)): (index, candidate)
                for index, candidate in enumerate(candidates, start=1)
            }
            for future in as_completed(submitted):
                index, (distance, location, sensor) = submitted[future]
                try:
                    item = future.result()
                    if item is not None:
                        output.append(item)
                except Exception as exc:
                    diag = exception_status(exc, stage="location_fetch", api_key=api_key)
                    location_errors.append({"location": str(location.get("name") or location.get("id") or f"candidate {index}"), **diag})
                    output.append({
                        "location": str(location.get("name") or f"OpenAQ location {location.get('id')}"),
                        "location_id": location.get("id"), "sensor_id": sensor.get("id") if isinstance(sensor, dict) else None,
                        "distance_km": round(distance, 1), "provider": _provider(location),
                        "license": _license_names(location), "source_attribution": _attribution_names(location),
                        "sensor_type": "Not stated by OpenAQ", "reference_or_low_cost": "Not stated by OpenAQ",
                        "units": _sensor_unit(sensor), "sensor_history_start": "Not supplied by OpenAQ",
                        "sensor_history_length_days": None, "sensor_history_latest": None,
                        "sensor_history_first": None, "sensor_history_first_reason": "Location fetch failed",
                        "sensor_history_latest_reason": "Location fetch failed", "first_returned_hour": None,
                        "latest_measurement": None, "hourly_values_in_query": 0, "hours_per_month": {},
                        "pagination": {"incomplete": True, "truncated": False, "pages": [], "pages_requested": 0,
                                       "reported_total_found_by_year": {}, "failure": diag},
                        "pagination_incomplete": True, "query_window": f"{COMPARISON_START} through {today.isoformat()}",
                        "fetch_error": type(exc).__name__, "series": pd.Series(dtype=float),
                    })
        try:
            return _assemble_report(output, session, today, seasonal_means, darussalam,
                                    len(nearby_locations), location_errors)
        except Exception as exc:
            # Keep all completed location work even if weather/model/pooled assembly fails.
            diagnostic = exception_status(exc, stage="report_assembly", api_key=api_key)
            locations_with_data = sum(int(item.get("hourly_values_in_query", 0) or 0) > 0 for item in output)
            return {
                "status": "partial" if locations_with_data else "failed",
                "locations": _public_locations(output),
                "locations_inspected": len(nearby_locations),
                "status_block": {"report_assembly_error": diagnostic, "location_errors": location_errors},
                "assembly_error": diagnostic["error_type"],
                "radius_km": OPENAQ_RADIUS_M / 1000,
                "source_note": "Some location data was retained, but report assembly did not finish." if locations_with_data else "Report assembly failed before any location data was available.",
            }
