"""Fetch and serialize the small hourly Open-Meteo fallback snapshot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from app.data_sources import fetch_openmeteo_weather, WEATHER_COLUMNS


def build_weather_snapshot(weather: pd.DataFrame, generated_at: datetime | None = None) -> dict:
    """Create a compact, testable snapshot with only model weather fields."""
    generated_at = generated_at or datetime.now(timezone.utc)
    if generated_at.tzinfo is None:
        raise ValueError("generated_at must be timezone-aware")
    frame = weather.sort_index().copy()
    frame.index = pd.DatetimeIndex(frame.index)
    frame = frame.loc[:, WEATHER_COLUMNS]
    local_now = pd.Timestamp(generated_at.astimezone(ZoneInfo("Asia/Dhaka")).replace(tzinfo=None)).floor("h")
    frame = frame.loc[(frame.index >= local_now - pd.Timedelta(hours=48)) &
                      (frame.index <= local_now + pd.Timedelta(hours=48))]
    rows = []
    for timestamp, values in frame.iterrows():
        rows.append({"timestamp": timestamp.strftime("%Y-%m-%dT%H:%M:%S"), **{
            column: None if pd.isna(values[column]) else float(values[column]) for column in WEATHER_COLUMNS
        }})
    if not rows:
        raise ValueError("cannot publish an empty weather snapshot")
    return {
        "schema_version": 1,
        "source": "Open-Meteo Weather Forecast API",
        "generated_at": generated_at.astimezone(timezone.utc).isoformat(),
        "timezone": "Asia/Dhaka",
        "hours": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("weather.json"))
    args = parser.parse_args()
    weather = fetch_openmeteo_weather(timeout=20, retries=2)
    snapshot = build_weather_snapshot(weather)
    args.output.write_text(json.dumps(snapshot, separators=(",", ":")), encoding="utf-8")
    print(f"Published {len(snapshot['hours'])} weather hours to {args.output}.")


if __name__ == "__main__":
    main()
