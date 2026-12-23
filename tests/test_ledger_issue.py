from datetime import datetime, timezone

import pandas as pd

from src.data import issue_ledger as ledger
from app.data_sources import parse_openmeteo_payload


def _synthetic_openmeteo_weather():
    starts = pd.date_range("2026-12-13 00:00", periods=24 * 11, freq="h")
    hours = list(range(len(starts)))
    return parse_openmeteo_payload({"hourly": {
        "time": starts.strftime("%Y-%m-%dT%H:%M").tolist(),
        "temperature_2m": [21 + (hour % 24) / 5 for hour in hours],
        "relative_humidity_2m": [60 + hour % 20 for hour in hours],
        "wind_speed_10m": [1 + (hour % 7) / 3 for hour in hours],
        "wind_direction_10m": [hour % 360 for hour in hours],
        "precipitation": [0.2 if hour % 13 == 0 else 0 for hour in hours],
        "surface_pressure": [1005 + (hour % 12) / 3 for hour in hours],
    }})


def test_issue_ledger_success_uses_shared_daily_inference(monkeypatch, tmp_path):
    now = datetime(2026, 12, 18, 19, 17, tzinfo=timezone.utc)
    weather = _synthetic_openmeteo_weather()
    assert weather.index.name == "timestamp" and weather.index.tz is None
    assert {"era5_temp", "era5_rh", "era5_ws", "era5_wd", "era5_precip", "era5_pressure", "weather_data_type"}.issubset(weather.columns)
    row = ledger.issue_row(now, weather_loader=lambda: weather)
    assert row["status"] == "issued"
    assert row["flags"] == ""
    assert row["nominal_slot"] == "01:00"
    assert row["issued_at_local"] == "2026-12-19T01:17:00+06:00"
    assert row["target_date_24h"] == "2026-12-20"
    assert row["target_date_48h"] == "2026-12-21"
    assert 5 < row["forecast_24h_mean"] < 400
    assert 5 < row["forecast_48h_mean"] < 400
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


def _row(status):
    row = {key: "" for key in ledger.FIELDS}
    row.update({"nominal_slot": "01:00", "target_date_24h": "2026-12-20", "target_date_48h": "2026-12-21", "status": status})
    return row


def test_issue_attempt_success_first_time_writes_result(monkeypatch, tmp_path):
    monkeypatch.setattr(ledger, "issue_row", lambda **kwargs: _row("issued"))
    output, result = tmp_path / "issued.csv", tmp_path / "result"
    monkeypatch.setattr("sys.argv", ["issue_ledger", "--output", str(output), "--result-file", str(result)])
    assert ledger.main() == 0
    assert result.read_text(encoding="utf-8") == "true"
    assert len(pd.read_csv(output)) == 1


def test_first_429_attempt_is_not_appended_and_second_attempt_succeeds(monkeypatch, tmp_path):
    statuses = iter(["weather_failed", "issued"])
    monkeypatch.setattr(ledger, "issue_row", lambda **kwargs: _row(next(statuses)))
    output, result = tmp_path / "issued.csv", tmp_path / "result"
    args = ["issue_ledger", "--output", str(output), "--result-file", str(result)]
    monkeypatch.setattr("sys.argv", args)
    assert ledger.main() == 0
    assert result.read_text(encoding="utf-8") == "false"
    assert not output.exists()
    assert ledger.main() == 0
    assert result.read_text(encoding="utf-8") == "true"
    saved = pd.read_csv(output)
    assert len(saved) == 1 and saved.loc[0, "status"] == "issued"


def test_final_failed_attempt_writes_failure_row(monkeypatch, tmp_path):
    monkeypatch.setattr(ledger, "issue_row", lambda **kwargs: _row("stale" if kwargs["final"] else "weather_failed"))
    output, result = tmp_path / "issued.csv", tmp_path / "result"
    monkeypatch.setattr("sys.argv", ["issue_ledger", "--output", str(output), "--result-file", str(result)])
    assert ledger.main() == 0 and result.read_text(encoding="utf-8") == "false" and not output.exists()
    assert ledger.main() == 0 and result.read_text(encoding="utf-8") == "false" and not output.exists()
    monkeypatch.setattr("sys.argv", ["issue_ledger", "--output", str(output), "--result-file", str(result), "--final", "--max-snapshot-age-hours", "8"])
    assert ledger.main() == 0
    saved = pd.read_csv(output)
    assert len(saved) == 1 and saved.loc[0, "status"] == "stale"
    assert result.read_text(encoding="utf-8") == "false"


def test_final_attempt_accepts_and_flags_aged_snapshot(monkeypatch):
    weather = _synthetic_openmeteo_weather()
    def fail(*args, **kwargs):
        raise RuntimeError("mocked HTTP 429")
    row = ledger.issue_row(
        datetime(2026, 12, 18, 19, 17, tzinfo=timezone.utc),
        weather_loader=fail,
        snapshot_loader=lambda now: (weather, 3.25),
        final=True,
        max_snapshot_age_hours=8,
    )
    assert row["status"] == "issued"
    assert row["weather_source"] == "github-weather-snapshot"
    assert row["weather_age_hours"] == 3.25
    assert "snapshot_aged" in row["flags"]
    assert 5 < row["forecast_24h_mean"] < 400


def test_inference_failure_emits_traceback_and_sanitized_status(monkeypatch, capsys):
    monkeypatch.setattr(ledger, "daily_outlook_at", lambda *args, **kwargs: (_ for _ in ()).throw(KeyError("broken parse C:\\private\\model.bin")))
    weather = _synthetic_openmeteo_weather()
    row = ledger.issue_row(
        datetime(2026, 12, 18, 19, 17, tzinfo=timezone.utc),
        weather_loader=lambda: weather,
    )
    captured = capsys.readouterr()
    assert row["status"] == "inference_failed"
    assert row["weather_error"].startswith("KeyError:")
    assert len(row["weather_error"]) <= 300
    assert "C:\\private\\model.bin" not in row["weather_error"]
    assert "Traceback (most recent call last)" in captured.err

