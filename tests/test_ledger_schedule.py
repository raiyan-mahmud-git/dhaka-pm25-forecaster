import csv
from datetime import datetime, timezone

import pandas as pd

from src.analysis.ledger_report import report_from_frames
from src.data import issue_ledger as ledger


def utc(value):
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


def test_late_schedule_keeps_its_slot_and_target_dates():
    afternoon = ledger.issue_identity(utc("2026-12-25T16:17:00"), "17 9 * * *")
    morning = ledger.issue_identity(utc("2026-12-24T19:17:00"), "17 19 * * *")
    assert afternoon["nominal_slot"] == "15:00"
    assert morning["nominal_slot"] == "01:00"
    assert afternoon["target_date_24h"] == morning["target_date_24h"] == "2026-12-26"
    assert afternoon["target_date_48h"] == morning["target_date_48h"] == "2026-12-27"
    assert afternoon["issue_delay_hours"] == round(7 + 17 / 60, 4)
    assert afternoon["nominal_slot"] != morning["nominal_slot"]


def test_trigger_date_survives_midnight_and_is_recorded(monkeypatch):
    def fail(*args):
        raise RuntimeError("weather unavailable")

    for stamp in ("2026-12-25T23:47:00", "2026-12-26T00:17:00"):
        row = ledger.issue_row(utc(stamp), schedule="17 19 * * *", weather_loader=fail, snapshot_loader=fail)
        assert row["nominal_slot"] == "01:00"
        assert row["target_date_24h"] == "2026-12-27"
        assert row["target_date_48h"] == "2026-12-28"
    assert row["issue_delay_hours"] == 5.2833


def test_duplicate_skips_before_inference(monkeypatch, tmp_path, capsys):
    now = utc("2026-12-25T16:17:00")
    identity = ledger.issue_identity(now, "17 9 * * *")
    path = tmp_path / "issued.csv"
    row = dict.fromkeys(ledger.FIELDS, "")
    row.update(identity, status="issued")
    ledger.append_issue(path, row)
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now
    monkeypatch.setattr(ledger, "datetime", FixedDatetime)
    monkeypatch.setattr(ledger, "issue_row", lambda **kwargs: (_ for _ in ()).throw(AssertionError("inference called")))
    monkeypatch.setattr("sys.argv", ["issue", "--output", str(path), "--schedule", "17 9 * * *"])
    assert ledger.main() == 0
    assert "slot already issued; skipping" in capsys.readouterr().out
    with path.open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 1


def test_old_ledger_header_is_upgraded(tmp_path):
    path = tmp_path / "issued.csv"
    path.write_text("nominal_slot,target_date_24h,target_date_48h,status\n01:00,2026-12-25,2026-12-26,issued\n", encoding="utf-8")
    row = dict.fromkeys(ledger.FIELDS, "")
    row.update(nominal_slot="15:00", target_date_24h="2026-12-25", target_date_48h="2026-12-26",
               status="issued", issue_delay_hours=7.2)
    assert ledger.append_issue(path, row)
    frame = pd.read_csv(path)
    assert len(frame) == 2 and frame.iloc[1]["issue_delay_hours"] == 7.2
    assert pd.isna(frame.iloc[0]["issue_delay_hours"])


def test_delay_bins_missed_slots_and_target_start_exclusion():
    rows = []
    for day, delay in [(1, 3), (2, 5), (3, 9), (4, 23)]:
        target = f"2026-12-{day + 1:02}"
        rows.append({"nominal_slot": "01:00", "target_date_24h": target, "target_date_48h": target,
                     "issued_at_local": f"2026-12-{day:02}T01:00:00+06:00",
                     "issue_delay_hours": delay, "status": "issued",
                     "forecast_24h_mean": 10, "seasonal_24h_mean": 20,
                     "forecast_24h_lower": 0, "forecast_24h_upper": 30,
                     "forecast_48h_mean": 10, "seasonal_48h_mean": 20,
                     "forecast_48h_lower": 0, "forecast_48h_upper": 30})
    rows[-1]["issued_at_local"] = "2026-12-05T00:00:00+06:00"
    obs = pd.DataFrame([{"target_date": f"2026-12-{day:02}", "monitor_id": "1",
                         "provider": "AirGradient", "daily_mean_ug_m3": 12, "status": "ok"}
                        for day in range(2, 6)])
    report = report_from_frames(pd.DataFrame(rows), obs, min_days=1, draws=10, as_of=utc("2026-12-05T10:00:00"))
    section = report["horizons"]["24h"]["01:00"]
    assert section["headline_count"] == 1
    assert section["late_count"] == 2
    assert section["by_issue_delay"]["up_to_3h"]["issued_count"] == 1
    assert section["by_issue_delay"]["3_to_8h"]["issued_count"] == 1
    assert section["by_issue_delay"]["above_8h"]["issued_count"] == 1
    assert section["excluded_after_target_count"] == 1
    assert section["missed_slot_count"] == 2
