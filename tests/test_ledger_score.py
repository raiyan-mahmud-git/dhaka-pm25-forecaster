from datetime import date, datetime, timezone

import pandas as pd

from src.data.score_ledger import fetch_monitor_day, active_monitors, pending_monitor_days, main


class Response:
    status_code = 200
    headers = {}
    def raise_for_status(self):
        pass
    def json(self):
        return {"meta": {"found": 17}, "results": [
            {"period": {"datetimeFrom": {"local": f"2026-12-22T{hour:02}:00:00+06:00"}}, "value": 10 + hour}
            for hour in range(17)
        ]}


class Session:
    def __init__(self): self.calls = []
    def get(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return Response()


def test_monitor_day_with_too_few_hours_keeps_only_count_and_status():
    session = Session()
    row = fetch_monitor_day(session, {"monitor_id": "55", "monitor": "sample", "provider": "AirGradient", "license": "CC BY 4.0", "units": "µg/m³", "attribution": "OpenAQ"}, date(2026, 12, 22), "mock-key")
    assert row["valid_hours"] == 17
    assert row["daily_mean_ug_m3"] == ""
    assert row["status"] == "too_few_hours"
    assert session.calls[0][1]["headers"]["X-API-Key"] == "mock-key"


def test_complete_local_day_counts_hour_starts_and_excludes_next_midnight():
    class FullDayResponse(Response):
        def json(self):
            rows = [{"period": {"datetimeFrom": {"utc": f"2026-12-22T{hour:02}:00:00+06:00"}}, "value": 10 + hour} for hour in range(24)]
            rows.append({"period": {"datetimeFrom": {"local": "2026-12-23T00:00:00+06:00"}}, "value": 999})
            return {"meta": {"found": 25}, "results": rows}

    session = Session()
    session.get = lambda *args, **kwargs: (session.calls.append((args, kwargs)) or FullDayResponse())
    row = fetch_monitor_day(session, {"monitor_id": "55"}, date(2026, 12, 22), "mock-key")
    assert row["valid_hours"] == 24
    assert row["status"] == "ok"
    assert row["daily_mean_ug_m3"] == 21.5
    assert session.calls[0][1]["params"]["datetime_from"] == "2026-12-21T18:00:00Z"
    assert session.calls[0][1]["params"]["datetime_to"] == "2026-12-22T18:00:00Z"


def test_active_monitor_selection_uses_recent_nonempty_records():
    monitors = active_monitors({"locations": [
        {"sensor_id": 1, "latest_measurement": "2026-12-22", "hourly_values_in_query": 5, "location": "A"},
        {"sensor_id": 2, "latest_measurement": None, "hourly_values_in_query": 0, "location": "B"},
    ]})
    assert [monitor["monitor_id"] for monitor in monitors] == ["1"]


def test_pending_score_days_catches_up_and_retries_too_few_hours_for_five_days():
    issued = pd.DataFrame({"target_date_24h": ["2026-12-17", "2026-12-18", "2026-12-22", "2026-12-23"]})
    observed = pd.DataFrame([
        {"target_date": "2026-12-17", "monitor_id": "1", "status": "too_few_hours"},
        {"target_date": "2026-12-18", "monitor_id": "1", "status": "too_few_hours"},
        {"target_date": "2026-12-21", "monitor_id": "1", "status": "ok"},
    ])
    monitors = [{"monitor_id": "1"}]
    now = datetime(2026, 12, 23, 6, 0, tzinfo=timezone.utc)  # noon Dhaka
    fetches, finalize = pending_monitor_days(issued, observed, monitors, now=now)
    assert [(day.isoformat(), monitor["monitor_id"]) for day, monitor in fetches] == [("2026-12-18", "1"), ("2026-12-22", "1")]
    assert finalize == [(date(2026, 12, 17), "1")]


def test_empty_api_key_skips_without_touching_ledger(monkeypatch, tmp_path, capsys):
    import src.data.score_ledger as scorer

    root = tmp_path
    ledger_dir = root / "data" / "ledger"
    ledger_dir.mkdir(parents=True)
    issued = ledger_dir / "issued.csv"
    issued.write_text("sentinel", encoding="utf-8")
    monkeypatch.setattr(scorer, "ROOT_DIR", root)
    monkeypatch.delenv("OPENAQ_API_KEY", raising=False)
    monkeypatch.setattr("sys.argv", ["score_ledger"])
    assert main() == 0
    assert capsys.readouterr().out.strip() == "skipped: no key"
    assert issued.read_text(encoding="utf-8") == "sentinel"
