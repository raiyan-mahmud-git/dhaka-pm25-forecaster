from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
import requests

from app import ledger_sources, pages
from src.analysis.ledger_report import issuance_summary


FIXTURES = Path(__file__).parent / "fixtures"
ISSUED = (FIXTURES / "ledger_issued_sample.csv").read_text(encoding="utf-8")
OBSERVED = (FIXTURES / "ledger_observed_sample.csv").read_text(encoding="utf-8")


class Response:
    def __init__(self, text="", status=200):
        self.text, self.status_code = text, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError()


class Session:
    def __init__(self, issued, observed):
        self.responses = {"issued.csv": issued, "observed.csv": observed}
        self.calls = []

    def get(self, url, timeout):
        self.calls.append(url)
        result = self.responses[url.rsplit("/", 1)[-1]]
        if isinstance(result, Exception):
            raise result
        return result


class Streamlit:
    def __init__(self):
        self.messages = []

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.messages.append((name, args))


@pytest.mark.parametrize("response,state", [
    (Response(status=404), "missing"),
    (Response(""), "empty"),
    (Response("status\n"), "empty"),
    (requests.Timeout(), "unavailable"),
    (Response(status=500), "unavailable"),
])
def test_issued_unavailable_states(response, state):
    session = Session(response, Response(OBSERVED))
    snapshot = ledger_sources.fetch_ledger_snapshot(base_url="https://example.test", session=session)
    assert snapshot.issued_state == state
    assert len(session.calls) == 1


@pytest.mark.parametrize("response,state", [
    (Response(status=404), "missing"), (Response(""), "empty"),
    (requests.Timeout(), "unavailable"), (Response(status=500), "unavailable"),
])
def test_issued_survives_missing_or_failed_observations(monkeypatch, response, state):
    session = Session(Response(ISSUED), response)
    snapshot = ledger_sources.fetch_ledger_snapshot(base_url="https://example.test", session=session)
    assert snapshot.issued_state == "ok" and snapshot.observed_state == state
    assert len(snapshot.issued) == 7
    st = Streamlit()
    monkeypatch.setattr(pages, "st", st)
    monkeypatch.setattr(pages, "_cached_ledger_frames", lambda: snapshot)
    pages._render_operational_record()
    assert any(name == "caption" and "Forecasts issued: 3" in args[0] for name, args in st.messages)
    assert any(name == "info" for name, _ in st.messages)
    assert not any(name == "dataframe" for name, _ in st.messages)


def test_old_csv_without_delay_and_manual_rows():
    from io import StringIO

    result = issuance_summary(pd.read_csv(StringIO(ISSUED)), as_of=datetime(2026, 12, 7, 12, tzinfo=timezone.utc))
    assert result["issued_count"] == 3
    assert result["status_counts"] == {"issued": 3, "stale": 1, "weather_failed": 1, "inference_failed": 1}
    assert result["aged_snapshot_count"] == 1
    assert result["delay_counts"] == {"up_to_3h": 1, "3_to_8h": 1, "above_8h": 1, "unknown": 0}
    assert result["manual_excluded"] == 1
    assert result["missed_slot_count"] == 9
    assert result["last_issued_local"] == "2026-12-03T10:00:00+06:00"


def test_scoring_collecting_then_ready(monkeypatch):
    snapshot = ledger_sources.fetch_ledger_snapshot(base_url="https://example.test",
                                                    session=Session(Response(ISSUED), Response(OBSERVED)))
    st = Streamlit()
    monkeypatch.setattr(pages, "st", st)
    monkeypatch.setattr(pages, "_cached_ledger_frames", lambda: snapshot)
    pages._render_operational_record()
    assert any(name == "caption" and "collecting" in args[0] for name, args in st.messages)
    assert not any(name == "dataframe" for name, _ in st.messages)

    base = snapshot.issued.iloc[0].to_dict()
    observation = snapshot.observed.iloc[0].to_dict()
    issued, observed = [], []
    for day in pd.date_range("2026-10-01", periods=30):
        issue_day = day - pd.Timedelta(days=1)
        issued.append({**base, "issued_at_utc": None, "issued_at_local": f"{issue_day.date()}T01:17:00+06:00",
                       "target_date_24h": str(day.date()), "target_date_48h": str(day.date())})
        observed.append({**observation, "target_date": str(day.date())})
    snapshot = ledger_sources.LedgerSnapshot(pd.DataFrame(issued), pd.DataFrame(observed), "ok", "ok")
    st.messages.clear()
    pages._render_operational_record()
    assert any(name == "dataframe" for name, _ in st.messages)
    assert any(name == "caption" and "range coverage by month" in args[0] for name, args in st.messages)


def test_unavailable_snapshot_is_cached(monkeypatch):
    calls = []
    def unavailable():
        calls.append(1)
        return ledger_sources.LedgerSnapshot(pd.DataFrame(), pd.DataFrame(), "unavailable", "not_requested")
    pages._cached_ledger_frames.clear()
    monkeypatch.setattr(pages, "fetch_ledger_snapshot", unavailable)
    try:
        assert pages._cached_ledger_frames().issued_state == "unavailable"
        assert pages._cached_ledger_frames().issued_state == "unavailable"
        assert len(calls) == 1
    finally:
        pages._cached_ledger_frames.clear()


@pytest.mark.parametrize("state", ["missing", "empty", "unavailable"])
def test_empty_or_missing_ledger_renders_short_message(monkeypatch, state):
    st = Streamlit()
    monkeypatch.setattr(pages, "st", st)
    monkeypatch.setattr(pages, "_cached_ledger_frames", lambda: ledger_sources.LedgerSnapshot(
        pd.DataFrame(), pd.DataFrame(), state, "not_requested"))
    pages._render_operational_record()
    assert any(name == "info" for name, _ in st.messages)
