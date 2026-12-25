import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from app.data_sources import (
    OPENMETEO_FORECAST_URL,
    OPENMETEO_AIR_QUALITY_URL,
    empty_weather,
    describe_openmeteo_error,
    fetch_openmeteo_cams_pm25,
    fetch_openmeteo_weather,
    fetch_weather_snapshot,
    freshness_state,
    latest_valid_reading,
    load_pm25_with_fallbacks,
    openmeteo_request_params,
    _openmeteo_retry_delay,
    parse_openmeteo_cams_payload,
    parse_openmeteo_payload,
    parse_recent_pm25_csv,
)
from app.inference import ModelBundle, forecast_at, hourly_input_grid, load_live_models, seasonal_baseline_forecast
from src.config import EPA_PM25_CATEGORIES
from src.features.build_features import FEATURE_COLS_A, pm25_to_epa_category
from src.data.publish_weather_snapshot import build_weather_snapshot

FIXTURES = Path(__file__).parent / "fixtures"


class FixedModel:
    def __init__(self, value):
        self.value = value

    def predict(self, frame):
        return np.array([self.value] * len(frame))


def test_openmeteo_response_uses_hour_ending_plus_one_alignment():
    payload = json.loads((FIXTURES / "openmeteo_forecast_sample.json").read_text(encoding="utf-8"))
    parsed = parse_openmeteo_payload(payload)
    assert list(parsed.index) == list(pd.date_range("2024-01-10 01:00", periods=3, freq="h"))
    assert parsed.loc["2024-01-10 01:00", "era5_temp"] == 18.2
    assert parsed.loc["2024-01-10 01:00", "era5_ws"] == 1.6
    assert parsed.loc["2024-01-10 03:00", "era5_pressure"] == 1012.6


def test_openmeteo_parameters_match_training_units_and_include_history():
    params = openmeteo_request_params()
    assert OPENMETEO_FORECAST_URL.endswith("/v1/forecast")
    assert params["past_days"] >= 3
    assert params["forecast_days"] >= 4
    assert params["timezone"] == "Asia/Dhaka"
    assert params["wind_speed_unit"] == "ms"
    assert set(params["hourly"].split(",")) == {
        "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "wind_direction_10m", "precipitation", "surface_pressure",
    }


def test_openmeteo_cams_pm25_shifts_two_hours_and_discards_future_valid_rows(monkeypatch):
    payload = {
        "timezone": "Asia/Dhaka",
        "hourly": {
            "time": ["2026-12-01T08:00", "2026-12-01T09:00", "2026-12-01T10:00", "2026-12-01T11:00"],
            "pm2_5": [30.0, 31.0, 32.0, 33.0],
        },
    }

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return payload

    def fake_get(url, params, timeout):
        assert url == OPENMETEO_AIR_QUALITY_URL
        assert params["domains"] == "cams_global"
        assert params["timezone"] == "Asia/Dhaka"
        return Response()

    monkeypatch.setattr("app.data_sources.requests.get", fake_get)
    parsed = fetch_openmeteo_cams_pm25(pd.Timestamp("2026-12-01 11:00"), retries=0)
    assert list(parsed.index) == list(pd.date_range("2026-12-01 10:00", periods=2, freq="h"))
    assert parsed["pm25"].tolist() == [30.0, 31.0]
    assert parsed["status"].tolist() == ["ok", "ok"]


def test_openmeteo_429_retries_after_server_delay(monkeypatch):
    payload = {"timezone": "Asia/Dhaka", "hourly": {"time": ["2026-12-01T08:00", "2026-12-01T09:00"], "pm2_5": [18.0, 19.0]}}
    calls = []
    class Response:
        def __init__(self, status=200):
            self.status_code = status
            self.headers = {"Retry-After": "0"} if status == 429 else {}
        def raise_for_status(self):
            if self.status_code == 429:
                raise requests.HTTPError("rate limited", response=self)
        def json(self):
            return payload
    def fake_get(*args, **kwargs):
        calls.append(1)
        return Response(429 if len(calls) == 1 else 200)
    monkeypatch.setattr("app.data_sources.requests.get", fake_get)
    monkeypatch.setattr("app.data_sources.time.sleep", lambda seconds: None)
    frame = fetch_openmeteo_cams_pm25(pd.Timestamp("2026-12-01 11:00"), retries=1)
    assert len(calls) == 2
    assert frame["pm25"].tolist() == [18.0, 19.0]
    assert parse_openmeteo_cams_payload(payload, pd.Timestamp("2026-12-01 10:00")).index.max() <= pd.Timestamp("2026-12-01 10:00")


def test_weather_long_retry_after_falls_back_without_waiting(monkeypatch):
    calls = []
    class Response:
        status_code = 429
        headers = {"Retry-After": "3600"}
        def json(self):
            return {"reason": "shared IP limit"}
        def raise_for_status(self):
            raise requests.HTTPError("rate limited", response=self)
    def fake_get(*args, **kwargs):
        calls.append(1)
        return Response()
    monkeypatch.setattr("app.data_sources.requests.get", fake_get)
    monkeypatch.setattr("app.data_sources.time.sleep", lambda _: pytest.fail("must not sleep for a long Retry-After"))
    monkeypatch.setattr("app.data_sources._weather_failure_until", 0.0)
    with pytest.raises(requests.HTTPError, match="HTTP 429: shared IP limit"):
        fetch_openmeteo_weather(retries=2)
    assert len(calls) == 1
    assert _openmeteo_retry_delay(requests.HTTPError(response=Response()), 0) == 3600.0


def test_weather_http_400_reports_status_and_api_reason_without_retry(monkeypatch):
    calls = []
    class Response:
        status_code = 400
        headers = {}
        def json(self):
            return {"reason": "Invalid latitude parameter"}
        def raise_for_status(self):
            raise requests.HTTPError("bad request", response=self)
    monkeypatch.setattr("app.data_sources.requests.get", lambda *a, **k: (calls.append(1) or Response()))
    monkeypatch.setattr("app.data_sources._weather_failure_until", 0.0)
    with pytest.raises(requests.HTTPError, match="HTTP 400: Invalid latitude parameter"):
        fetch_openmeteo_weather(retries=2)
    assert len(calls) == 1


@pytest.mark.parametrize("status", [429, 503])
def test_weather_retries_429_and_5xx_then_succeeds(monkeypatch, status):
    payload = json.loads((FIXTURES / "openmeteo_forecast_sample.json").read_text(encoding="utf-8"))
    calls = []
    class Response:
        def __init__(self, code):
            self.status_code = code
            self.headers = {"Retry-After": "0"} if code == status else {}
        def json(self):
            if self.status_code != 200:
                return {"reason": "temporary shared-IP limit"}
            return payload
        def raise_for_status(self):
            if self.status_code != 200:
                raise requests.HTTPError("temporary", response=self)
    def fake_get(*args, **kwargs):
        calls.append(1)
        return Response(status if len(calls) == 1 else 200)
    monkeypatch.setattr("app.data_sources.requests.get", fake_get)
    monkeypatch.setattr("app.data_sources.time.sleep", lambda _: None)
    monkeypatch.setattr("app.data_sources._weather_failure_until", 0.0)
    result = fetch_openmeteo_weather(retries=2)
    assert len(calls) == 2
    assert len(result) == 3


def test_weather_timeout_retries_and_failure_cache_expires_after_five_minutes(monkeypatch):
    calls = []
    monkeypatch.setattr("app.data_sources.requests.get", lambda *a, **k: (calls.append(1) or (_ for _ in ()).throw(requests.Timeout("slow"))))
    monkeypatch.setattr("app.data_sources.time.sleep", lambda _: None)
    monkeypatch.setattr("app.data_sources.time.monotonic", lambda: 100.0)
    monkeypatch.setattr("app.data_sources._weather_failure_until", 0.0)
    with pytest.raises(requests.HTTPError, match="request timed out"):
        fetch_openmeteo_weather(retries=1)
    assert len(calls) == 2
    with pytest.raises(requests.HTTPError, match="request timed out"):
        fetch_openmeteo_weather(retries=1)
    assert len(calls) == 2
    assert describe_openmeteo_error(requests.Timeout("x")) == "request timed out"


def test_weather_failure_cache_is_limited_to_five_minutes(monkeypatch):
    calls, current = [], [50.0]
    def fail(*args, **kwargs):
        calls.append(1)
        response = type("Response", (), {"status_code": 400, "headers": {}, "json": lambda self: {"reason": "bad field"}})()
        raise requests.HTTPError("bad", response=response)
    monkeypatch.setattr("app.data_sources.requests.get", fail)
    monkeypatch.setattr("app.data_sources.time.monotonic", lambda: current[0])
    monkeypatch.setattr("app.data_sources._weather_failure_until", 0.0)
    with pytest.raises(requests.HTTPError):
        fetch_openmeteo_weather(retries=0)
    with pytest.raises(requests.HTTPError):
        fetch_openmeteo_weather(retries=0)
    assert len(calls) == 1
    current[0] += 301
    with pytest.raises(requests.HTTPError):
        fetch_openmeteo_weather(retries=0)
    assert len(calls) == 2


def test_weather_snapshot_build_and_parse_roundtrip():
    now = pd.Timestamp("2024-07-15 12:00")
    weather = _weather_at(pd.date_range(now - pd.Timedelta(hours=72), periods=169, freq="h", name="timestamp"))
    generated = pd.Timestamp("2024-07-15T06:00:00Z").to_pydatetime()
    payload = build_weather_snapshot(weather, generated)
    parsed, age = parse_snapshot_for_test(payload, now)
    expected = pd.date_range(now - pd.Timedelta(hours=48), now + pd.Timedelta(hours=72), freq="h")
    assert len(payload["hours"]) == 121
    assert payload["coverage_start"] == expected[0].strftime("%Y-%m-%dT%H:%M:%S")
    assert payload["coverage_end"] == expected[-1].strftime("%Y-%m-%dT%H:%M:%S")
    assert all(set(row) == {"timestamp", "era5_temp", "era5_rh", "era5_ws", "era5_wd", "era5_precip", "era5_pressure"}
               for row in payload["hours"])
    assert age == 0
    assert len(parsed) == 121
    assert parsed.index.name == "timestamp"


def test_fetch_weather_snapshot_uses_configured_raw_url_and_mocked_json(monkeypatch):
    from app.data_sources import fetch_weather_snapshot
    now = pd.Timestamp("2024-07-15 12:00")
    payload = json.loads((FIXTURES / "weather_snapshot_sample.json").read_text(encoding="utf-8"))
    seen = {}
    class Response:
        def raise_for_status(self):
            pass
        def json(self):
            return payload
    def fake_get(url, timeout):
        seen.update(url=url, timeout=timeout)
        return Response()
    monkeypatch.setattr("app.data_sources.requests.get", fake_get)
    monkeypatch.setattr("app.data_sources.weather_snapshot_url", lambda: "https://example.test/weather.json")
    parsed, age = fetch_weather_snapshot(now)
    assert seen["url"] == "https://example.test/weather.json"
    assert len(parsed) == 3
    assert parsed.loc["2024-07-15 12:00", "era5_temp"] == 31.0
    assert age == 0


def parse_snapshot_for_test(payload, now):
    from app.data_sources import parse_weather_snapshot
    return parse_weather_snapshot(payload, now)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(9.0, "Good"), (9.1, "Moderate"), (35.5, "Unhealthy for Sensitive Groups"),
     (55.5, "Unhealthy"), (125.5, "Very Unhealthy"), (225.5, "Hazardous")],
)
def test_epa_category_thresholds_use_shared_function(value, expected):
    assert pm25_to_epa_category(value)[0] == expected


def test_every_configured_epa_category_has_a_reachable_lower_boundary():
    for name, lower, _, _, _ in EPA_PM25_CATEGORIES:
        assert pm25_to_epa_category(lower)[0] == name


def test_freshness_thresholds():
    assert freshness_state(6) == "fresh"
    assert freshness_state(6.1) == "delayed"
    assert freshness_state(24) == "delayed"
    assert freshness_state(24.1) == "stale"


def test_live_models_are_separate_and_gate_is_per_horizon():
    live = load_live_models()
    assert set(live.point) == {24, 48}
    assert set(live.q10) == {24, 48}
    assert set(live.q90) == {24, 48}
    assert live.horizon_gate["24h"]["status"] == "passed"
    assert live.horizon_gate["48h"]["status"] == "low_confidence"


def test_failed_live_gate_uses_historical_demo_without_requesting_api(monkeypatch):
    from app import pages

    monkeypatch.setattr(pages, "live_models_gate_passed", lambda: False)
    monkeypatch.setattr(
        pages,
        "_cached_cams_pm25",
        lambda now: pytest.fail("live API should not be called when model gate fails"),
    )
    context = pages.get_forecast_context()
    assert context["is_demo"] is True
    assert context["source"] == "bundled measured demo sample"
    assert any("24-hour" in warning for warning in context["source_warnings"])


def _weather_at(index):
    return pd.DataFrame({column: [1.0] * len(index) for column in ("era5_temp", "era5_rh", "era5_ws", "era5_wd", "era5_precip", "era5_pressure")}, index=index)


def test_weather_older_than_two_hours_uses_seasonal_baseline(monkeypatch):
    from app import pages
    now = pd.Timestamp("2024-07-15 12:00")
    weather = _weather_at(pd.DatetimeIndex([now-pd.Timedelta(hours=3)], name="timestamp"))
    monkeypatch.setattr(pages, "_now_label", lambda: now)
    monkeypatch.setattr(pages, "live_models_gate_passed", lambda: True)
    monkeypatch.setattr(pages, "_cached_weather", lambda: weather)
    context = pages.get_forecast_context()
    assert context["baseline_fallback"] is True
    assert context["freshness"] == "baseline"
    assert "3.0 hours old" in context["source_warnings"][0]
    assert context["baseline_forecasts"]["24h"]["target_timestamp"] == now+pd.Timedelta(hours=24)


def test_weather_exactly_two_hours_old_is_eligible(monkeypatch):
    from app import pages
    now = pd.Timestamp("2024-07-15 12:00")
    weather = _weather_at(pd.DatetimeIndex([now-pd.Timedelta(hours=2)], name="timestamp"))
    monkeypatch.setattr(pages, "_now_label", lambda: now)
    monkeypatch.setattr(pages, "live_models_gate_passed", lambda: True)
    monkeypatch.setattr(pages, "_cached_weather", lambda: weather)
    context = pages.get_forecast_context()
    assert context["baseline_fallback"] is False
    assert context["weather_age_hours"] == 2


def test_weather_api_failure_uses_seasonal_baseline(monkeypatch):
    from app import pages
    now = pd.Timestamp("2024-07-15 12:00")
    monkeypatch.setattr(pages, "_now_label", lambda: now)
    monkeypatch.setattr(pages, "live_models_gate_passed", lambda: True)
    monkeypatch.setattr(pages, "_cached_weather", lambda: (_ for _ in ()).throw(requests.HTTPError("rate limited")))
    context = pages.get_forecast_context()
    assert context["baseline_fallback"] is True
    assert "Weather unavailable" in context["source_warnings"][0]


def test_weather_api_429_uses_fresh_published_snapshot_and_reports_source(monkeypatch):
    from app import pages
    now = pd.Timestamp("2024-07-15 12:00")
    response = type("Response", (), {
        "status_code": 429,
        "headers": {},
        "json": lambda self: {"reason": "Shared IP rate limit exceeded"},
    })()
    error = requests.HTTPError("Too Many Requests", response=response)
    monkeypatch.setattr(pages, "_now_label", lambda: now)
    monkeypatch.setattr(pages, "live_models_gate_passed", lambda: True)
    monkeypatch.setattr(pages, "_cached_weather", lambda: (_ for _ in ()).throw(error))
    monkeypatch.setattr(pages, "_cached_weather_snapshot", lambda timestamp: (_weather_at(pd.DatetimeIndex([now], name="timestamp")), 0.0))
    context = pages.get_forecast_context()
    assert context["baseline_fallback"] is False
    assert context["weather_source"] == "GitHub live-data weather snapshot (Open-Meteo)"
    assert context["weather_error"] == "HTTP 429: Shared IP rate limit exceeded"
    assert "published GitHub weather snapshot" in context["source_warnings"][0]


def test_published_snapshot_older_than_two_hours_uses_seasonal_baseline(monkeypatch):
    from app import pages
    now = pd.Timestamp("2024-07-15 12:00")
    weather = _weather_at(pd.DatetimeIndex([now], name="timestamp"))
    monkeypatch.setattr(pages, "_now_label", lambda: now)
    monkeypatch.setattr(pages, "live_models_gate_passed", lambda: True)
    monkeypatch.setattr(pages, "_cached_weather", lambda: (_ for _ in ()).throw(requests.HTTPError("unavailable")))
    monkeypatch.setattr(pages, "_cached_weather_snapshot", lambda timestamp: (weather, 3.4))
    context = pages.get_forecast_context()
    assert context["baseline_fallback"] is True
    assert "3.4 hours old" in context["source_warnings"][0]


def test_cams_api_failure_does_not_fallback_weather_only_model(monkeypatch):
    from app import pages
    now = pd.Timestamp("2024-01-15 12:00")
    weather = _weather_at(pd.DatetimeIndex([now], name="timestamp"))
    monkeypatch.setattr(pages, "_now_label", lambda: now)
    monkeypatch.setattr(pages, "live_models_gate_passed", lambda: True)
    monkeypatch.setattr(pages, "_cached_weather", lambda: weather)
    monkeypatch.setattr(pages, "_cached_cams_pm25", lambda timestamp: (_ for _ in ()).throw(requests.Timeout("timeout")))
    context = pages.get_forecast_context(include_current_cams=True)
    assert context["baseline_fallback"] is False
    assert context["current_pm25"] is None
    assert "Optional current CAMS" in context["source_warnings"][0]


def test_forecast_context_does_not_fetch_optional_cams_by_default(monkeypatch):
    from app import pages
    now = pd.Timestamp("2024-01-15 12:00")
    monkeypatch.setattr(pages, "_now_label", lambda: now)
    monkeypatch.setattr(pages, "live_models_gate_passed", lambda: True)
    monkeypatch.setattr(pages, "_cached_weather", lambda: _weather_at(pd.DatetimeIndex([now], name="timestamp")))
    monkeypatch.setattr(pages, "_cached_cams_pm25", lambda timestamp: pytest.fail("Forecast must not fetch optional CAMS PM"))
    context = pages.get_forecast_context()
    assert context["baseline_fallback"] is False
    assert context["current_pm25"] is None
    assert context["source_warnings"] == []


def test_seasonal_baseline_uses_future_month_hour_average():
    result = seasonal_baseline_forecast(pd.Timestamp("2024-01-31 12:00"), 24)
    assert result["target_timestamp"] == pd.Timestamp("2024-02-01 12:00")
    assert result["point"] > 0


def test_recent_live_csv_parsing_deduplicates_and_keeps_statuses():
    text = "timestamp,pm25,status,data_type\n2026-12-01 10:00,48,ok,MEASURED\n2026-12-01 10:00,49,ok,MEASURED\n2026-12-01 11:00,,no_reading,MEASURED\n"
    parsed = parse_recent_pm25_csv(text)
    assert len(parsed) == 2
    assert parsed.iloc[0]["pm25"] == 49
    assert pd.isna(parsed.iloc[1]["pm25"])
    assert parsed.iloc[1]["status"] == "no_reading"


def test_full_pm_api_outage_falls_back_to_demo_with_visible_reason():
    now = pd.Timestamp("2026-12-01 12:00")
    def fail():
        raise OSError("offline")
    demo = pd.DataFrame(
        {"pm25": [42.0], "status": ["demo"]},
        index=pd.DatetimeIndex([now], name="timestamp"),
    )
    frame, meta = load_pm25_with_fallbacks(
        now,
        csv_loader=fail,
        direct_loader=fail,
        demo_loader=lambda timestamp: (demo, "synthetic demo fixture"),
    )
    assert meta["is_demo"] is True
    assert meta["source"] == "synthetic demo fixture"
    assert latest_valid_reading(frame) == (now, 42.0)
    assert any("Live CSV unavailable" in item for item in meta["warnings"])
    assert any("Direct AirNow unavailable" in item for item in meta["warnings"])


def _bundle(point=100.0, q10=40.0, q90=35.0, delta=2.0):
    return ModelBundle(
        point={24: FixedModel(point), 48: FixedModel(point)},
        q10={24: FixedModel(q10), 48: FixedModel(q10)},
        q90={24: FixedModel(q90), 48: FixedModel(q90)},
        deltas={24: delta, 48: delta},
    )


def _recent_inputs(now):
    index = pd.date_range(end=now, periods=168, freq="h", name="timestamp")
    pm = pd.DataFrame({"pm25": np.linspace(40, 70, len(index))}, index=index)
    weather = pd.DataFrame({
        "era5_temp": 20.0, "era5_rh": 70.0, "era5_ws": 1.5,
        "era5_wd": 270.0, "era5_precip": 0.0, "era5_pressure": 1010.0,
    }, index=index)
    return pm, weather


def test_hourly_grid_reindexes_gaps_and_discards_future_rows():
    now = pd.Timestamp("2026-12-01 12:00")
    pm, weather = _recent_inputs(now)
    gap = now - pd.Timedelta(hours=9)
    pm = pm.drop(index=gap)
    pm.loc[now + pd.Timedelta(hours=1)] = 99999
    weather.loc[now + pd.Timedelta(hours=1)] = 99999
    pm_grid, weather_grid = hourly_input_grid(pm, weather, now)
    assert len(pm_grid) == 168
    assert pm_grid.index.equals(weather_grid.index)
    assert pd.isna(pm_grid.loc[gap, "pm25"])
    assert pm_grid.index.max() == now
    assert 99999 not in pm_grid["pm25"].values


def test_adjusted_quantiles_are_sorted_clipped_and_contain_headline():
    now = pd.Timestamp("2026-12-01 12:00")
    pm, weather = _recent_inputs(now)
    result = forecast_at(pm, weather, now, models=_bundle())
    for forecast in result["forecasts"].values():
        assert forecast["q10"] <= forecast["q90"]
        assert forecast["q10"] <= forecast["point"] <= forecast["q90"]
        assert forecast["q10"] >= 0
        assert forecast["q90"] >= 0
    assert result["forecasts"]["24h"]["q10"] == 37
    assert result["forecasts"]["24h"]["q90"] == 38
    assert result["forecasts"]["24h"]["point"] == 38


def test_forecast_handles_completely_missing_weather():
    now = pd.Timestamp("2026-12-01 12:00")
    pm, _ = _recent_inputs(now)
    result = forecast_at(pm, empty_weather(), now, models=_bundle())
    assert set(result["forecasts"]) == {"24h", "48h"}
    assert "Weather is unavailable at the forecast issue time." in result["warnings"]
    assert all(pd.isna(result["features"].iloc[0][name]) for name in FEATURE_COLS_A if name.startswith("era5_"))


def test_forecast_is_not_affected_by_future_input_rows():
    now = pd.Timestamp("2026-12-01 12:00")
    pm, weather = _recent_inputs(now)
    baseline = forecast_at(pm, weather, now, models=_bundle(point=25, q10=10, q90=45))
    future = now + pd.Timedelta(hours=1)
    pm.loc[future] = 1e6
    weather.loc[future] = 1e6
    after_future = forecast_at(pm, weather, now, models=_bundle(point=25, q10=10, q90=45))
    assert baseline["features"].equals(after_future["features"])
    assert baseline["forecasts"] == after_future["forecasts"]
    assert list(after_future["features"].columns) == FEATURE_COLS_A
