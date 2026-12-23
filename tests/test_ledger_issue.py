from datetime import datetime, timezone

import pandas as pd

from src.data import issue_ledger as ledger
from app.data_sources import parse_openmeteo_payload


def _fake_outlook(*args, **kwargs):
    def aggregate(value):
        return {
            "daily_mean": {"point": value, "lower": value - 10, "upper": value + 10},
            "night_00_05": {"point": value - 3},
            "morning_06_11": {"point": value - 1},
            "afternoon_12_17": {"point": value + 1},
            "evening_18_23": {"point": value + 3},
        }
    return {
        "24h": {"target_date": pd.Timestamp("2026-12-20"), "aggregates": aggregate(100)},
        "48h": {"target_date": pd.Timestamp("2026-12-21"), "aggregates": aggregate(110)},
    }


def test_issue_ledger_success_uses_shared_daily_inference(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ledger, "daily_outlook_at", lambda *a, **k: (calls.append((a, k)) or _fake_outlook()))
    monkeypatch.setattr(ledger, "load_live_models", lambda: object())
    monkeypatch.setattr(ledger, "seasonal_daily_outlook", lambda date: {"daily_mean": {"point": 90 if date.day == 20 else 95}, "night_00_05": {}, "morning_06_11": {}, "afternoon_12_17": {}, "evening_18_23": {}})
    now = datetime(2026, 12, 18, 19, 17, tzinfo=timezone.utc)
    # Exact index convention from parse_openmeteo_payload: naive Dhaka labels,
    # shifted from source-hour starts to local hour-ending timestamps.
    weather = parse_openmeteo_payload({"hourly": {
        "time": ["2026-12-18T23:00"],
        "temperature_2m": [25], "relative_humidity_2m": [70], "wind_speed_10m": [2],
        "wind_direction_10m": [180], "precipitation": [0], "surface_pressure": [1000],
    }})
    assert weather.index.equals(pd.DatetimeIndex(["2026-12-19 00:00"], name="timestamp"))
    row = ledger.issue_row(now, weather_loader=lambda: weather)
    assert row["status"] == "issued"
    assert row["nominal_slot"] == "01:00"
    assert row["issued_at_local"] == "2026-12-19T01:17:00+06:00"
    assert row["forecast_24h_mean"] == 100
    assert row["seasonal_24h_mean"] == 90
    assert calls
    assert calls[0][0][1] == pd.Timestamp("2026-12-19 01:00")
    assert ledger.append_issue(tmp_path / "issued.csv", row)
    assert not ledger.append_issue(tmp_path / "issued.csv", row)


def test_issue_ledger_records_weather_failure(monkeypatch):
    monkeypatch.setattr(ledger, "load_live_models", lambda: object())
    def fail(*args, **kwargs):
        raise RuntimeError("mocked HTTP 429")
    row = ledger.issue_row(
        datetime(2026, 12, 18, 19, 17, tzinfo=timezone.utc),
        weather_loader=fail,
        snapshot_loader=fail,
    )
    assert row["status"] == "weather_failed"
    assert "429" in row["weather_error"]


def test_failed_duplicate_does_not_block_successful_issue(tmp_path):
    path = tmp_path / "issued.csv"
    failed = {key: "" for key in ledger.FIELDS}
    failed.update({"nominal_slot": "01:00", "target_date_24h": "2026-12-20", "target_date_48h": "2026-12-21", "status": "weather_failed"})
    assert ledger.append_issue(path, failed)
    issued = dict(failed, status="issued")
    assert ledger.append_issue(path, issued)
    assert not ledger.append_issue(path, issued)


def test_manual_event_flag_is_appended(monkeypatch):
    row = {key: "" for key in ledger.FIELDS}
    row["flags"] = "october"
    monkeypatch.setattr(ledger, "issue_row", lambda **kwargs: dict(row))
    monkeypatch.setattr(ledger, "append_issue", lambda path, value: value["flags"] == "october;manual")
    monkeypatch.setattr("sys.argv", ["issue_ledger", "--event", "workflow_dispatch"])
    assert ledger.main() == 0

