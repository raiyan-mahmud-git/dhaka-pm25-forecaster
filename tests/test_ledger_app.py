from datetime import date

import pandas as pd
import pyarrow as pa

from app import ledger_sources, pages


class Response:
    def __init__(self, text): self.text = text
    def raise_for_status(self): pass


class Session:
    def __init__(self): self.urls = []
    def get(self, url, timeout):
        self.urls.append(url)
        if url.endswith("issued.csv"):
            return Response("issued_at_utc,issued_at_local,nominal_slot,target_date_24h,target_date_48h,status,forecast_24h_mean,forecast_24h_lower,forecast_24h_upper,seasonal_24h_mean,forecast_48h_mean,forecast_48h_lower,forecast_48h_upper,seasonal_48h_mean\n2026-12-01T19:00:00+00:00,2026-12-02T01:00:00+06:00,01:00,2026-12-03,2026-12-04,issued,40,20,60,45,42,20,60,46\n")
        return Response("target_date,monitor_id,monitor,provider,license,units,daily_mean_ug_m3,valid_hours,status,attribution\n2026-12-03,1,Sample,AirGradient,CC BY 4.0,µg/m³,50,24,ok,OpenAQ\n")


def test_ledger_csv_reader_uses_configured_raw_base_url():
    session = Session()
    issued, observed = ledger_sources.fetch_ledger_frames(base_url="https://example.test/ledger", session=session)
    assert issued.iloc[0]["nominal_slot"] == "01:00"
    assert observed.iloc[0]["daily_mean_ug_m3"] == 50
    assert session.urls == ["https://example.test/ledger/issued.csv", "https://example.test/ledger/observed.csv"]


def test_operational_section_gracefully_handles_missing_data(monkeypatch):
    messages = []
    class FakeStreamlit:
        def __getattr__(self, name):
            return lambda *args, **kwargs: messages.append((name, args))
    monkeypatch.setattr(pages, "st", FakeStreamlit())
    monkeypatch.setattr(pages, "_cached_ledger_frames", lambda: (_ for _ in ()).throw(FileNotFoundError()))
    pages._render_operational_record()
    assert any(name == "info" and "temporarily unavailable" in args[0] for name, args in messages)


def test_operational_tables_convert_to_arrow(monkeypatch):
    days = pd.date_range("2026-11-01", periods=30, freq="D").strftime("%Y-%m-%d")
    issued = pd.DataFrame([{
        "nominal_slot": "01:00", "target_date_24h": day, "target_date_48h": day,
        "issued_at_local": f"{(pd.Timestamp(day) - pd.Timedelta(days=1)).date()}T01:17:00+06:00",
        "status": "issued", "weather_source": "github-weather-snapshot", "flags": "snapshot_aged",
        "forecast_24h_mean": 40, "forecast_24h_lower": 20, "forecast_24h_upper": 60,
        "seasonal_24h_mean": 45, "forecast_48h_mean": 42, "forecast_48h_lower": 20,
        "forecast_48h_upper": 60, "seasonal_48h_mean": 45,
    } for day in days])
    observed = pd.DataFrame([{
        "target_date": day, "monitor_id": "1", "monitor": "Sample", "provider": "AirGradient",
        "license": "CC BY 4.0", "units": "µg/m³", "daily_mean_ug_m3": 50,
        "valid_hours": 24, "status": "ok", "attribution": "OpenAQ",
    } for day in days])
    captions = []
    class FakeStreamlit:
        def __getattr__(self, name):
            if name == "dataframe":
                return lambda frame, *args, **kwargs: pa.Table.from_pandas(frame, preserve_index=False)
            if name == "caption":
                return lambda value, *args, **kwargs: captions.append(value)
            return lambda *args, **kwargs: None
    monkeypatch.setattr(pages, "st", FakeStreamlit())
    monkeypatch.setattr(pages, "_cached_ledger_frames", lambda: ledger_sources.LedgerSnapshot(issued, observed, "ok", "ok"))
    pages._render_operational_record()
    assert any("Forecasts that used a snapshot more than 2 hours old: 30" in caption for caption in captions)
    assert any("model or parsing failures: 0" in caption for caption in captions)


def test_secrets_helpers_fall_back_on_non_file_errors(monkeypatch):
    import streamlit as st
    from app import data_sources

    class BrokenSecrets:
        def get(self, key, default=None):
            raise RuntimeError("secrets backend unavailable")

    monkeypatch.delenv("LIVE_PM25_CSV_URL", raising=False)
    monkeypatch.delenv("OPENMETEO_FALLBACK_URL", raising=False)
    monkeypatch.delenv("FORECAST_LEDGER_BASE_URL", raising=False)
    monkeypatch.setattr(st, "secrets", BrokenSecrets())

    assert data_sources.live_csv_url() is None
    assert data_sources.weather_snapshot_url() == data_sources.WEATHER_SNAPSHOT_URL
    assert ledger_sources.ledger_base_url() == ledger_sources.DEFAULT_LEDGER_BASE_URL
