from datetime import date, datetime

import pandas as pd
import requests

from src.data import score_ledger as scorer


def test_failed_monitor_does_not_stop_other_monitors(monkeypatch, tmp_path):
    def fetch(session, monitor, target, key):
        if monitor["monitor_id"] == "1":
            raise requests.HTTPError("404")
        return {**monitor, "target_date": target.isoformat(), "valid_hours": 24,
                "daily_mean_ug_m3": 25, "status": "ok"}

    monkeypatch.setattr(scorer, "fetch_monitor_day", fetch)
    rows = scorer.score_day(date(2026, 12, 8), [{"monitor_id": "1"}, {"monitor_id": "2"}],
                            "mock", session=object(), output=tmp_path / "observed.csv")
    assert [row["status"] for row in rows] == ["fetch_error", "ok"]


def test_recent_partial_ok_is_retried_and_better_count_is_retained(monkeypatch, tmp_path):
    issued = pd.DataFrame({"target_date_24h": ["2026-12-08", "2026-12-09", "2026-12-10"]})
    observed = pd.DataFrame([
        {"target_date": day, "monitor_id": "1", "status": "ok", "valid_hours": 19}
        for day in issued["target_date_24h"]
    ])
    fetches, _ = scorer.pending_monitor_days(issued, observed, [{"monitor_id": "1"}],
                                             now=datetime(2026, 12, 11, 12))
    assert [day for day, _ in fetches] == [date(2026, 12, 9), date(2026, 12, 10)]
    output = tmp_path / "observed.csv"
    observed.assign(daily_mean_ug_m3=30).to_csv(output, index=False)
    monkeypatch.setattr(scorer, "fetch_monitor_day", lambda session, monitor, target, key:
                        {**monitor, "target_date": target.isoformat(), "status": "ok",
                         "valid_hours": 18, "daily_mean_ug_m3": 40})
    scorer.score_day(date(2026, 12, 10), [{"monitor_id": "1"}], "mock", session=object(), output=output)
    saved = pd.read_csv(output)
    assert saved.loc[saved.target_date == "2026-12-10", "valid_hours"].iloc[0] == 19


def test_request_pacer_waits_between_requests():
    clock = [0.0]
    delays = []

    def sleep(delay):
        delays.append(delay)
        clock[0] += delay

    pacer = scorer.RequestPacer(clock=lambda: clock[0], sleep=sleep)
    pacer.wait()
    pacer.wait()
    pacer.wait()
    assert len(delays) == 2
    assert all(abs(delay - 1.1) < 1e-9 for delay in delays)


def test_zero_active_monitors_exits_one(monkeypatch, tmp_path, capsys):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/openaq_comparison.json").write_text('{"locations": []}', encoding="utf-8")
    monkeypatch.setattr(scorer, "ROOT_DIR", tmp_path)
    monkeypatch.setenv("OPENAQ_API_KEY", "mock")
    monkeypatch.setattr("sys.argv", ["score_ledger"])
    assert scorer.main() == 1
    assert "active monitors=0" in capsys.readouterr().out
