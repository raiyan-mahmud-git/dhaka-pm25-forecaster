"""Create one operational forecast-ledger row using the app inference path."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from app.data_sources import (
    describe_openmeteo_error,
    fetch_openmeteo_weather,
    fetch_weather_snapshot,
)
from app.inference import daily_outlook_at, load_live_models, seasonal_daily_outlook
from src.config import MODELS_DIR, ROOT_DIR

LOCAL = ZoneInfo("Asia/Dhaka")
FIELDS = [
    "issued_at_utc", "issued_at_local", "nominal_slot", "target_date_24h", "target_date_48h",
    "model_commit", "model_sha256", "weather_source", "weather_age_hours", "weather_error",
    "forecast_24h_mean", "forecast_24h_dayparts_json", "forecast_24h_lower", "forecast_24h_upper",
    "seasonal_24h_mean", "forecast_48h_mean", "forecast_48h_dayparts_json", "forecast_48h_lower",
    "forecast_48h_upper", "seasonal_48h_mean", "status", "flags",
]


def _model_hash() -> str:
    digest = hashlib.sha256()
    for horizon in (24, 48):
        for suffix in ("",):
            path = MODELS_DIR / f"live_{horizon}h.joblib"
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        for kind in ("q10", "q90"):
            path = MODELS_DIR / f"live_{horizon}h_{kind}.joblib"
            if path.exists():
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def _slot(local_now: datetime) -> str:
    return min(("01:00", "15:00"), key=lambda value: min(abs(local_now.hour - int(value[:2])), 24 - abs(local_now.hour - int(value[:2]))))


def _inference_failure(row: dict, exc: Exception) -> None:
    traceback.print_exc(file=sys.stderr)
    message = " ".join(str(exc).split())
    message = re.sub(r"(?:[A-Za-z]:[\\/]|/)(?:[^\\/\s:]+[\\/])*[^\\/\s:]*", "<path>", message)
    row["status"] = "inference_failed"
    row["weather_error"] = f"{type(exc).__name__}: {message}"[:300]


def _is_parse_failure(exc: Exception) -> bool:
    parse_errors = (ValueError, TypeError, KeyError, AttributeError)
    return isinstance(exc, parse_errors) or isinstance(getattr(exc, "__cause__", None), parse_errors)


def issue_row(now_utc: datetime | None = None, *, weather_loader=None, snapshot_loader=None, models=None, calibration=None, model_commit="unknown", final=False, max_snapshot_age_hours=2.0) -> dict:
    now_utc = now_utc or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        raise ValueError("now_utc must be timezone-aware")
    actual_local_now = now_utc.astimezone(LOCAL)
    local_now = actual_local_now.replace(minute=0, second=0, microsecond=0)
    inference_now = pd.Timestamp(local_now.replace(tzinfo=None))
    row = {key: "" for key in FIELDS}
    row.update({"issued_at_utc": now_utc.isoformat(), "issued_at_local": actual_local_now.isoformat(), "nominal_slot": _slot(local_now), "model_commit": model_commit, "status": "weather_failed", "weather_source": "unavailable"})
    row["model_sha256"] = _model_hash()
    row["target_date_24h"] = (pd.Timestamp(local_now).normalize() + pd.Timedelta(days=1)).date().isoformat()
    row["target_date_48h"] = (pd.Timestamp(local_now).normalize() + pd.Timedelta(days=2)).date().isoformat()
    row["flags"] = "october" if local_now.month == 10 else ""
    weather_loader = weather_loader or fetch_openmeteo_weather
    snapshot_loader = snapshot_loader or fetch_weather_snapshot
    weather_error = ""
    try:
        weather = weather_loader()
    except Exception as exc:
        if _is_parse_failure(exc):
            _inference_failure(row, exc)
            return row
        weather_error = describe_openmeteo_error(exc)
        try:
            weather, age = snapshot_loader(inference_now)
            source = "github-weather-snapshot"
        except Exception as snapshot_exc:
            if _is_parse_failure(snapshot_exc):
                _inference_failure(row, snapshot_exc)
            else:
                row["weather_error"] = (weather_error + "; snapshot: " + describe_openmeteo_error(snapshot_exc))[:300]
            return row
    else:
        source = "open-meteo-forecast"
        try:
            weather.index = pd.DatetimeIndex(weather.index)
            if weather.index.tz is not None:
                weather.index = weather.index.tz_convert(LOCAL).tz_localize(None)
            current = weather.index[weather.index <= inference_now]
            age = max(0.0, (inference_now - current.max()).total_seconds() / 3600) if len(current) else 999.0
        except Exception as exc:
            _inference_failure(row, exc)
            return row
    row["weather_source"] = source
    row["weather_age_hours"] = round(float(age), 3)
    row["weather_error"] = weather_error
    allowed_age = max_snapshot_age_hours if final and source == "github-weather-snapshot" else 2.0
    if age > allowed_age:
        row["status"] = "stale"
        return row
    try:
        result = daily_outlook_at(weather, inference_now, models=models or load_live_models(), calibration=calibration)
        for horizon in (24, 48):
            outlook_result = result["outlooks"][f"{horizon}h"]
            outlook = outlook_result["aggregates"]
            row[f"target_date_{horizon}h"] = pd.Timestamp(outlook_result["target_date"]).date().isoformat()
            prefix = f"forecast_{horizon}h"
            row[f"{prefix}_mean"] = outlook["daily_mean"]["point"]
            row[f"{prefix}_lower"] = outlook["daily_mean"]["lower"]
            row[f"{prefix}_upper"] = outlook["daily_mean"]["upper"]
            row[f"{prefix}_dayparts_json"] = json.dumps({k: v["point"] for k, v in outlook.items() if k != "daily_mean"}, separators=(",", ":"))
            baseline = seasonal_daily_outlook(outlook_result["target_date"])
            row[f"seasonal_{horizon}h_mean"] = baseline["daily_mean"]["point"]
        if source == "github-weather-snapshot" and age > 2:
            flags = [value for value in row["flags"].split(";") if value]
            row["flags"] = ";".join(dict.fromkeys([*flags, "snapshot_aged"]))
        row["status"] = "issued"
    except Exception as exc:
        _inference_failure(row, exc)
    return row


def append_issue(path: Path, row: dict) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            existing = list(csv.DictReader(handle))
    identity = (row["nominal_slot"], row["target_date_24h"], row["target_date_48h"])
    if any(
        item.get("status") == "issued"
        and (item.get("nominal_slot"), item.get("target_date_24h"), item.get("target_date_48h")) == identity
        for item in existing
    ):
        return False
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if not path.stat().st_size:
            writer.writeheader()
        writer.writerow(row)
    return True


def _already_issued(path: Path, row: dict) -> bool:
    if not path.exists():
        return False
    identity = (row["nominal_slot"], row["target_date_24h"], row["target_date_48h"])
    with path.open(encoding="utf-8", newline="") as handle:
        return any(
            item.get("status") == "issued"
            and (item.get("nominal_slot"), item.get("target_date_24h"), item.get("target_date_48h")) == identity
            for item in csv.DictReader(handle)
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "data/ledger/issued.csv")
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--event", default="schedule", choices=("schedule", "workflow_dispatch"))
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--max-snapshot-age-hours", type=float, default=2.0)
    parser.add_argument("--result-file", type=Path)
    args = parser.parse_args()
    row = issue_row(model_commit=args.commit, final=args.final, max_snapshot_age_hours=args.max_snapshot_age_hours)
    if args.event == "workflow_dispatch":
        flags = [value for value in row["flags"].split(";") if value]
        row["flags"] = ";".join(dict.fromkeys([*flags, "manual"]))
    already_issued = _already_issued(args.output, row)
    should_append = args.final or row["status"] == "issued"
    added = append_issue(args.output, row) if should_append else False
    issued = row["status"] == "issued" or already_issued
    if args.result_file:
        args.result_file.parent.mkdir(parents=True, exist_ok=True)
        args.result_file.write_text("true" if issued else "false", encoding="utf-8")
    print(f"ledger_issue status={row['status']} source={row['weather_source']} age_hours={row['weather_age_hours']} appended={added} issued={str(issued).lower()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
