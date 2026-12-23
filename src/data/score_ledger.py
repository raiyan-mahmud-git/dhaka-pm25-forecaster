"""Fetch daily OpenAQ monitor aggregates for forecast-ledger scoring."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from src.config import ROOT_DIR

API = "https://api.openaq.org/v3"
FIELDS = ["target_date", "monitor_id", "monitor", "provider", "license", "units", "daily_mean_ug_m3", "valid_hours", "status", "attribution"]


def default_target_date(now: datetime | None = None) -> date:
    """Return the previous completed Asia/Dhaka calendar day."""
    local_now = now or datetime.now(ZoneInfo("Asia/Dhaka"))
    if local_now.tzinfo is None:
        local_now = local_now.replace(tzinfo=ZoneInfo("Asia/Dhaka"))
    else:
        local_now = local_now.astimezone(ZoneInfo("Asia/Dhaka"))
    return local_now.date() - timedelta(days=1)


def active_monitors(report: dict) -> list[dict]:
    rows = []
    for item in report.get("locations", []):
        if item.get("sensor_id") and item.get("latest_measurement") and item.get("hourly_values_in_query", 0):
            rows.append({"monitor_id": str(item["sensor_id"]), "monitor": item["location"], "provider": item.get("provider", "Not supplied"), "license": item.get("license", "Not supplied"), "units": item.get("units", "µg/m³"), "attribution": item.get("source_attribution", "OpenAQ")})
    return rows


def fetch_monitor_day(session, monitor: dict, target_date: date, api_key: str, *, sleep=time.sleep) -> dict:
    start = pd.Timestamp(target_date, tz="Asia/Dhaka").tz_convert("UTC").isoformat().replace("+00:00", "Z")
    end = (pd.Timestamp(target_date, tz="Asia/Dhaka") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)).tz_convert("UTC").isoformat().replace("+00:00", "Z")
    values, page, found = [], 1, None
    while True:
        response = None
        for attempt in range(3):
            response = session.get(f"{API}/sensors/{monitor['monitor_id']}/hours", headers={"X-API-Key": api_key}, params={"datetime_from": start, "datetime_to": end, "limit": 1000, "page": page}, timeout=20)
            if response.status_code < 500 and response.status_code != 429:
                response.raise_for_status()
                break
            if attempt == 2:
                response.raise_for_status()
            retry_after = response.headers.get("Retry-After", "")
            try:
                delay = min(60.0, float(retry_after))
            except (TypeError, ValueError):
                delay = min(20.0, 2.0 ** attempt)
            sleep(delay)
        payload = response.json()
        batch = payload.get("results", []) if isinstance(payload, dict) else []
        values.extend(item for item in batch if isinstance(item, dict))
        meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
        try:
            found = int(meta.get("found"))
        except (TypeError, ValueError, AttributeError):
            found = None
        if not batch or found is None or page * 1000 >= found:
            break
        page += 1
    hourly = {}
    for item in values:
        period = item.get("period") or {}
        stamp = period.get("datetimeTo") or period.get("datetime_to") or {}
        stamp = stamp.get("local") or stamp.get("utc") if isinstance(stamp, dict) else stamp
        if not stamp:
            continue
        ts = pd.Timestamp(stamp)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("Asia/Dhaka").tz_localize(None)
        val = pd.to_numeric(item.get("value"), errors="coerce")
        if pd.notna(val) and float(val) >= 0:
            hourly[ts.floor("h")] = float(val)
    count = len(hourly)
    return {**monitor, "target_date": target_date.isoformat(), "valid_hours": count, "daily_mean_ug_m3": sum(hourly.values()) / count if count >= 18 else "", "status": "ok" if count >= 18 else "too_few_hours"}


def score_day(target_date: date, monitors: list[dict], api_key: str, *, session=None, output: Path | None = None) -> list[dict]:
    if not api_key:
        raise ValueError("OPENAQ_API_KEY is not configured")
    owns_session = session is None
    session = session or requests.Session()
    try:
        rows = [fetch_monitor_day(session, monitor, target_date, api_key) for monitor in monitors]
    finally:
        if owns_session:
            session.close()
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        old = list(csv.DictReader(output.open(encoding="utf-8", newline=""))) if output.exists() else []
        keyed = {(r["target_date"], r["monitor_id"]): r for r in old}
        for row in rows:
            keyed[(row["target_date"], row["monitor_id"])] = row
        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(keyed.values())
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-date", type=date.fromisoformat, default=default_target_date())
    parser.add_argument("--issued", type=Path, default=ROOT_DIR / "data/ledger/issued.csv")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "data/ledger/observed.csv")
    args = parser.parse_args()
    key = os.environ.get("OPENAQ_API_KEY", "")
    report = json.loads((ROOT_DIR / "reports/openaq_comparison.json").read_text(encoding="utf-8"))
    rows = score_day(args.target_date, active_monitors(report), key, output=args.output)
    print(f"ledger_score target_date={args.target_date} monitors={len(rows)} qualifying={sum(r['status'] == 'ok' for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
