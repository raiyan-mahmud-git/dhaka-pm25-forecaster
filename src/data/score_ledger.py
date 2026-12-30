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


class RequestPacer:
    def __init__(self, interval=1.1, clock=time.monotonic, sleep=time.sleep):
        self.interval, self.clock, self.sleep = interval, clock, sleep
        self.last = None

    def wait(self):
        if self.last is not None:
            delay = self.interval - (self.clock() - self.last)
            if delay > 0:
                self.sleep(delay)
        self.last = self.clock()


_request_pacer = RequestPacer()


def active_monitors(report: dict) -> list[dict]:
    rows = []
    for item in report.get("locations", []):
        if item.get("sensor_id") and item.get("latest_measurement") and item.get("hourly_values_in_query", 0):
            rows.append({"monitor_id": str(item["sensor_id"]), "monitor": item["location"], "provider": item.get("provider", "Not supplied"), "license": item.get("license", "Not supplied"), "units": item.get("units", "µg/m³"), "attribution": item.get("source_attribution", "OpenAQ")})
    return rows


def fetch_monitor_day(session, monitor: dict, target_date: date, api_key: str, *, sleep=time.sleep, pace=None) -> dict:
    pace = pace or _request_pacer.wait
    start = pd.Timestamp(target_date, tz="Asia/Dhaka").tz_convert("UTC").isoformat().replace("+00:00", "Z")
    end = (pd.Timestamp(target_date, tz="Asia/Dhaka") + pd.Timedelta(days=1)).tz_convert("UTC").isoformat().replace("+00:00", "Z")
    values, page, found = [], 1, None
    while True:
        response = None
        for attempt in range(3):
            pace()
            try:
                response = session.get(f"{API}/sensors/{monitor['monitor_id']}/hours", headers={"X-API-Key": api_key}, params={"datetime_from": start, "datetime_to": end, "limit": 1000, "page": page}, timeout=20)
            except (requests.Timeout, requests.ConnectionError):
                if attempt == 2:
                    raise
                sleep(min(20.0, 2.0 ** attempt))
                continue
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
        stamp = period.get("datetimeFrom") or period.get("datetime_from") or {}
        stamp = stamp.get("local") or stamp.get("utc") if isinstance(stamp, dict) else stamp
        if not stamp:
            continue
        ts = pd.Timestamp(stamp)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("Asia/Dhaka").tz_localize(None)
        val = pd.to_numeric(item.get("value"), errors="coerce")
        if ts.date() == target_date and pd.notna(val) and float(val) >= 0:
            hourly[ts.floor("h")] = float(val)
    count = len(hourly)
    return {**monitor, "target_date": target_date.isoformat(), "valid_hours": count, "daily_mean_ug_m3": sum(hourly.values()) / count if count >= 18 else "", "status": "ok" if count >= 18 else "too_few_hours"}


def _write_csv_atomic(output: Path, rows: list[dict]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, output)


def _merge_observed_rows(existing: list[dict], new_rows: list[dict]) -> list[dict]:
    keyed = {(r["target_date"], r["monitor_id"]): r for r in existing}
    for row in new_rows:
        key = (row["target_date"], row["monitor_id"])
        previous = keyed.get(key)
        if previous:
            try:
                old_hours = int(previous.get("valid_hours") or 0)
            except (TypeError, ValueError):
                old_hours = 0
            if previous.get("status") != "fetch_error" and (
                row["status"] == "fetch_error" or int(row["valid_hours"]) < old_hours
            ):
                continue
        keyed[key] = row
    return list(keyed.values())


def score_day(target_date: date, monitors: list[dict], api_key: str, *, session=None, output: Path | None = None) -> list[dict]:
    if not api_key:
        raise ValueError("OPENAQ_API_KEY is not configured")
    owns_session = session is None
    session = session or requests.Session()
    try:
        rows = []
        for monitor in monitors:
            try:
                rows.append(fetch_monitor_day(session, monitor, target_date, api_key))
            except Exception:
                rows.append({**monitor, "target_date": target_date.isoformat(), "valid_hours": 0,
                             "daily_mean_ug_m3": "", "status": "fetch_error"})
    finally:
        if owns_session:
            session.close()
    if output:
        old = list(csv.DictReader(output.open(encoding="utf-8", newline=""))) if output.exists() else []
        _write_csv_atomic(output, _merge_observed_rows(old, rows))
    return rows


def pending_monitor_days(issued: pd.DataFrame, observed: pd.DataFrame, monitors: list[dict], *, now: datetime | None = None) -> tuple[list[tuple[date, dict]], list[tuple[date, str]]]:
    """Return fetches and too-few-hour rows that have aged past the retry window."""
    local_now = now or datetime.now(ZoneInfo("Asia/Dhaka"))
    if local_now.tzinfo is None:
        local_now = local_now.replace(tzinfo=ZoneInfo("Asia/Dhaka"))
    else:
        local_now = local_now.astimezone(ZoneInfo("Asia/Dhaka"))
    completed_through = local_now.date() - timedelta(days=1)
    target_dates: set[date] = set()
    for col in ("target_date_24h", "target_date_48h"):
        if col in issued:
            target_dates.update(pd.to_datetime(issued[col], errors="coerce").dropna().dt.date)
    scored = {}
    if not observed.empty and {"target_date", "monitor_id", "status"}.issubset(observed.columns):
        for row in observed.to_dict("records"):
            try:
                scored[(date.fromisoformat(str(row["target_date"])), str(row["monitor_id"]))] = row
            except (TypeError, ValueError):
                continue
    to_fetch, to_finalize = [], []
    for target in sorted(day for day in target_dates if day <= completed_through):
        age = (local_now.date() - target).days
        for monitor in monitors:
            monitor_id = str(monitor["monitor_id"])
            previous = scored.get((target, monitor_id))
            status = str(previous.get("status")) if previous else None
            hours = pd.to_numeric(previous.get("valid_hours"), errors="coerce") if previous else None
            if (status is None or status == "fetch_error" or (status == "too_few_hours" and age <= 5)
                    or (status == "ok" and pd.notna(hours) and hours < 24 and age <= 2)):
                to_fetch.append((target, monitor))
            elif status == "too_few_hours" and age > 5:
                to_finalize.append((target, monitor_id))
    return to_fetch, to_finalize


def mark_final_too_few_hours(output: Path, keys: list[tuple[date, str]]) -> None:
    if not keys or not output.exists():
        return
    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    finalize = {(day.isoformat(), monitor_id) for day, monitor_id in keys}
    for row in rows:
        if (row.get("target_date"), str(row.get("monitor_id"))) in finalize and row.get("status") == "too_few_hours":
            row["status"] = "final_too_few_hours"
    _write_csv_atomic(output, rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--issued", type=Path, default=ROOT_DIR / "data/ledger/issued.csv")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "data/ledger/observed.csv")
    args = parser.parse_args()
    key = os.environ.get("OPENAQ_API_KEY", "")
    if not key:
        print("skipped: no key")
        return 0
    report = json.loads((ROOT_DIR / "reports/openaq_comparison.json").read_text(encoding="utf-8"))
    monitors = active_monitors(report)
    print(f"active monitors={len(monitors)}")
    if not monitors:
        return 1
    if not args.issued.exists():
        print("ledger_score no issued ledger yet")
        return 0
    issued = pd.read_csv(args.issued)
    observed = pd.read_csv(args.output) if args.output.exists() else pd.DataFrame(columns=FIELDS)
    fetches, finalize = pending_monitor_days(issued, observed, monitors)
    rows = []
    for target, monitor in fetches:
        rows.extend(score_day(target, [monitor], key, output=None))
    if rows or (finalize and args.output.exists()):
        if args.output.exists():
            with args.output.open(encoding="utf-8", newline="") as handle:
                existing_rows = list(csv.DictReader(handle))
        else:
            existing_rows = []
        merged = _merge_observed_rows(existing_rows, rows)
        if finalize:
            finalize_keys = {(day.isoformat(), monitor_id) for day, monitor_id in finalize}
            for row in merged:
                if (row.get("target_date"), str(row.get("monitor_id"))) in finalize_keys and row.get("status") == "too_few_hours":
                    row["status"] = "final_too_few_hours"
        _write_csv_atomic(args.output, merged)
    print(f"ledger_score monitor_days={len(rows)} qualifying={sum(r['status'] == 'ok' for r in rows)} finalized={len(finalize)}")
    if rows and all(r["status"] == "fetch_error" for r in rows):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
