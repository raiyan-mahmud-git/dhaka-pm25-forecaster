"""Read the public operational ledger CSVs without contacting OpenAQ."""

from __future__ import annotations

import os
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
        except (FileNotFoundError, KeyError):
            value = None
    return str(value or DEFAULT_LEDGER_BASE_URL).rstrip("/")


def fetch_ledger_frames(*, base_url: str | None = None, session=None, timeout: float = 8.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_url = (base_url or ledger_base_url()).rstrip("/")
    session = session or requests
    frames = []
    for name in ("issued.csv", "observed.csv"):
        response = session.get(f"{base_url}/{name}", timeout=timeout)
        response.raise_for_status()
        frames.append(pd.read_csv(StringIO(response.text)))
    return frames[0], frames[1]
