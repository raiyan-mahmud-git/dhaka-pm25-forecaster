from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import pages
from app import streamlit_app


@pytest.mark.parametrize(
    ("page", "heading"),
    [
        ("Forecast", "Dhaka air outlook"),
        ("History Explorer", "History explorer"),
        ("Model Performance", "Model performance"),
        ("About / Data", "About / Data"),
    ],
)
def test_dashboard_page_smoke(monkeypatch, page, heading):
    monkeypatch.setattr(
        streamlit_app,
        "get_forecast_context",
        lambda **kwargs: {
            "now": pd.Timestamp("2026-12-09 10:00"),
            "is_demo": True,
            "baseline_fallback": False,
            "source": "historical demo",
            "current_pm25": None,
        },
    )
    monkeypatch.setattr(
        pages,
        "_cached_ledger_frames",
        lambda: pages.LedgerSnapshot(pd.DataFrame(), pd.DataFrame(), "empty", "not_requested"),
    )
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "streamlit_app.py", default_timeout=30).run()
    app.radio[0].set_value(page).run()
    assert not app.exception
    assert not app.error
    assert any(title.value == heading for title in app.title)
