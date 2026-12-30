"""Read the public operational ledger CSVs without contacting OpenAQ."""

from __future__ import annotations

import os
from dataclasses import dataclass
from io import StringIO

import pandas as pd
import requests

DEFAULT_LEDGER_BASE_URL = "https://raw.githubusercontent.com/raiyan-mahmud-git/dhaka-pm25-forecaster/ledger/data/ledger"


def ledger_base_url() -> str:
    value = os.getenv("FORECAST_LEDGER_BASE_URL")
    if not value:
        try:
            import streamlit as st
            value = st.secrets.get("FORECAST_LEDGER_BASE_URL")
        except Exception:  # Streamlit secrets are absent in local and test environments.
            value = None
    return str(value or DEFAULT_LEDGER_BASE_URL).rstrip("/")


@dataclass
class LedgerSnapshot:
    issued: pd.DataFrame
    observed: pd.DataFrame
    issued_state: str
    observed_state: str


def _read_csv(session, url: str, timeout: float) -> tuple[pd.DataFrame, str]:
    try:
        response = session.get(url, timeout=timeout)
        if getattr(response, "status_code", 200) == 404:
            return pd.DataFrame(), "missing"
        response.raise_for_status()
        frame = pd.read_csv(StringIO(response.text))
        return frame, "empty" if frame.empty else "ok"
    except pd.errors.EmptyDataError:
        return pd.DataFrame(), "empty"
    except (requests.RequestException, OSError, pd.errors.ParserError, UnicodeError):
        return pd.DataFrame(), "unavailable"


def fetch_ledger_snapshot(*, base_url: str | None = None, session=None, timeout: float = 8.0) -> LedgerSnapshot:
    base_url = (base_url or ledger_base_url()).rstrip("/")
    session = session or requests
    issued, issued_state = _read_csv(session, f"{base_url}/issued.csv", timeout)
    if issued_state != "ok":
        return LedgerSnapshot(issued, pd.DataFrame(), issued_state, "not_requested")
    observed, observed_state = _read_csv(session, f"{base_url}/observed.csv", timeout)
    return LedgerSnapshot(issued, observed, issued_state, observed_state)


def fetch_ledger_frames(**kwargs) -> tuple[pd.DataFrame, pd.DataFrame]:
    snapshot = fetch_ledger_snapshot(**kwargs)
    return snapshot.issued, snapshot.observed
