from datetime import datetime, timezone

import pandas as pd

from src.data import issue_ledger as ledger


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
    now = datetime(2026, 12, 18, 19, 0, tzinfo=timezone.utc)
    weather = pd.DataFrame({"era5_temp": [25]}, index=pd.DatetimeIndex([pd.Timestamp("2026-12-19 00:00")]))
    row = ledger.issue_row(now, weather_loader=lambda: weather)
    assert row["status"] == "issued"
    assert row["nominal_slot"] == "01:00"
    assert row["forecast_24h_mean"] == 100
    assert row["seasonal_24h_mean"] == 90
    assert calls
    assert ledger.append_issue(tmp_path / "issued.csv", row)
    assert not ledger.append_issue(tmp_path / "issued.csv", row)


def test_issue_ledger_records_weather_failure(monkeypatch):
    monkeypatch.setattr(ledger, "load_live_models", lambda: object())
    def fail(*args, **kwargs):
        raise RuntimeError("mocked HTTP 429")
    row = ledger.issue_row(
        datetime(2026, 12, 18, 19, 0, tzinfo=timezone.utc),
        weather_loader=fail,
        snapshot_loader=fail,
    )
    assert row["status"] == "weather_failed"
    assert "429" in row["weather_error"]

