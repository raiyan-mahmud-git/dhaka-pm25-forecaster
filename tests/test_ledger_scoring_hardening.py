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


def test_main_writes_observed_csv_once_atomically(monkeypatch, tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/openaq_comparison.json").write_text(
        '{"locations": [{"sensor_id": 1, "location": "A", "latest_measurement": "2026-12-10", "hourly_values_in_query": 1},'
        ' {"sensor_id": 2, "location": "B", "latest_measurement": "2026-12-10", "hourly_values_in_query": 1}]}',
        encoding="utf-8",
    )
    ledger_dir = tmp_path / "data" / "ledger"
    ledger_dir.mkdir(parents=True)
    pd.DataFrame({"target_date_24h": ["2026-12-08", "2026-12-09"]}).to_csv(ledger_dir / "issued.csv", index=False)
    monkeypatch.setattr(scorer, "ROOT_DIR", tmp_path)
    monkeypatch.setenv("OPENAQ_API_KEY", "mock")
    monkeypatch.setattr("sys.argv", ["score_ledger"])
    monkeypatch.setattr(
        scorer,
        "fetch_monitor_day",
        lambda session, monitor, target, key: {
            **monitor, "target_date": target.isoformat(), "valid_hours": 24,
            "daily_mean_ug_m3": 25.0, "status": "ok",
        },
    )
    replaces = []
    real_replace = scorer.os.replace

    def tracking_replace(src, dst):
        replaces.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(scorer.os, "replace", tracking_replace)
    assert scorer.main() == 0
    assert len(replaces) == 1
    assert replaces[0][0].endswith(".tmp")
    assert replaces[0][1].endswith("observed.csv")
    saved = pd.read_csv(ledger_dir / "observed.csv")
    assert len(saved) == 4
    assert not (ledger_dir / "observed.csv.tmp").exists()


def test_fetch_monitor_day_retries_timeout_and_connection_error_with_pacing():
    class FlakyResponse:
        status_code = 200
        headers = {}

        def raise_for_status(self):
            pass

        def json(self):
            return {"meta": {"found": 1}, "results": [
                {"period": {"datetimeFrom": {"local": "2026-12-22T00:00:00+06:00"}}, "value": 42.0}
            ]}

    class FlakySession:
        def __init__(self):
            self.calls = 0

        def get(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise requests.Timeout("timed out")
            if self.calls == 2:
                raise requests.ConnectionError("reset")
            return FlakyResponse()

    sleeps = []
    paces = []
    session = FlakySession()
    row = scorer.fetch_monitor_day(
        session, {"monitor_id": "55"}, date(2026, 12, 22), "mock-key",
        sleep=sleeps.append, pace=lambda: paces.append(1),
    )
    assert row["valid_hours"] == 1
    assert row["status"] == "too_few_hours"
    assert session.calls == 3
    assert len(paces) == 3
    assert sleeps == [1.0, 2.0]


def test_main_exits_nonzero_when_every_attempted_fetch_errors(monkeypatch, tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/openaq_comparison.json").write_text(
        '{"locations": [{"sensor_id": 1, "location": "A", "latest_measurement": "2026-12-10", "hourly_values_in_query": 1}]}',
        encoding="utf-8",
    )
    ledger_dir = tmp_path / "data" / "ledger"
    ledger_dir.mkdir(parents=True)
    pd.DataFrame({"target_date_24h": ["2026-12-08"]}).to_csv(ledger_dir / "issued.csv", index=False)
    monkeypatch.setattr(scorer, "ROOT_DIR", tmp_path)
    monkeypatch.setenv("OPENAQ_API_KEY", "mock")
    monkeypatch.setattr("sys.argv", ["score_ledger"])

    def fail(session, monitor, target, key):
        raise requests.ConnectionError("network down")

    monkeypatch.setattr(scorer, "fetch_monitor_day", fail)
    assert scorer.main() == 1


def test_main_exits_zero_when_monitor_returns_zero_hours_without_error(monkeypatch, tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/openaq_comparison.json").write_text(
        '{"locations": [{"sensor_id": 1, "location": "A", "latest_measurement": "2026-12-10", "hourly_values_in_query": 1}]}',
        encoding="utf-8",
    )
    ledger_dir = tmp_path / "data" / "ledger"
    ledger_dir.mkdir(parents=True)
    pd.DataFrame({"target_date_24h": ["2026-12-08"]}).to_csv(ledger_dir / "issued.csv", index=False)
    monkeypatch.setattr(scorer, "ROOT_DIR", tmp_path)
    monkeypatch.setenv("OPENAQ_API_KEY", "mock")
    monkeypatch.setattr("sys.argv", ["score_ledger"])
    monkeypatch.setattr(
        scorer,
        "fetch_monitor_day",
        lambda session, monitor, target, key: {
            **monitor, "target_date": target.isoformat(), "valid_hours": 0,
            "daily_mean_ug_m3": "", "status": "too_few_hours",
        },
    )
    assert scorer.main() == 0
