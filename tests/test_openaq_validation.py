import numpy as np
import pandas as pd
import pytest

from app import openaq_validation as openaq
from src.models import audit_openaq_local_cache as local_openaq_audit
from src.models import build_openaq_comparison


class _ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, frame):
        return np.full(len(frame), self.value, dtype=float)


class _Models:
    feature_columns = ["era5_temp", "era5_temp_lag_24h", "hour"]
    point = {24: _ConstantModel(40), 48: _ConstantModel(40)}
    q10 = {24: _ConstantModel(35), 48: _ConstantModel(35)}
    q90 = {24: _ConstantModel(45), 48: _ConstantModel(45)}
    deltas = {24: 0.0, 48: 0.0}


def test_deseasonalized_metrics_remove_month_hour_cycles():
    index = pd.date_range("2023-01-01", periods=24 * 31, freq="h", name="timestamp")
    base = np.asarray([20 + ts.month * 3 + ts.hour for ts in index], dtype=float)
    actual = base + np.sin(np.arange(len(index)) / 3)
    prediction = base + np.sin(np.arange(len(index)) / 3) * 0.8
    metrics = openaq._metric_set(actual, prediction, index)
    assert metrics["correlation"] > 0.99
    assert metrics["deseasonalized_correlation"] > 0.99


def test_network_group_results_cluster_shared_days_and_calculate_matched_levels():
    index = pd.date_range("2026-12-01", periods=8, freq="h", name="timestamp")
    a = pd.DataFrame({"actual": [10.0] * 8, "model": [8.0] * 8, "baseline": [13.0] * 8}, index=index)
    b = pd.DataFrame({"actual": [20.0] * 8, "model": [18.0] * 8, "baseline": [23.0] * 8}, index=index)
    output = [
        {"location": "Tolarbag [DPHI-C2AHR Unit, JU (s3)]", "comparison": {h: {"_paired_rows": a} for h in ("24h", "48h")}},
        {"location": "Dhanmondi, Road No. 7 | Dhaka | Smart Air Bangladesh", "comparison": {h: {"_paired_rows": b} for h in ("24h", "48h")}},
    ]
    pair = {
        "monitor_a": output[0]["location"], "monitor_b": output[1]["location"],
        "shared_hours": 8, "monitor_a_mean_on_shared_hours_ug_m3": 100.0,
        "monitor_b_mean_on_shared_hours_ug_m3": 50.0,
        "correlation": 0.8,
    }
    result = openaq._network_group_results(output, {h: {"monitor_pairs": [pair]} for h in ("24h", "48h")})
    for horizon in ("24h", "48h"):
        metrics = result[horizon]["networks"]
        assert metrics["AirGradient · DPHI-C2AHR"]["n_monitor_hours"] == 8
        assert metrics["Smart Air Bangladesh"]["n_monitors"] == 1
        assert metrics["AirGradient · DPHI-C2AHR"]["mae_difference_model_minus_baseline_ug_m3"] == -1
        levels = result[horizon]["matched_network_levels"]
        assert levels["network_a_to_b_mean_ratio"] == 2
        assert levels["network_a_minus_b_mean_gap_ug_m3"] == 50
        assert len(levels["pairwise_monitor_means_on_shared_hours"]) == 1
        assert metrics["AirGradient · DPHI-C2AHR"][
            "paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae"
        ] == openaq._clustered_day_ci(a)
        assert openaq._daily_block_ci(
            a.actual.to_numpy(), a.model.to_numpy(), a.baseline.to_numpy(), pd.DatetimeIndex(a.index)
        ) == openaq._clustered_day_ci(a)


def test_local_cache_robustness_summary_has_only_aggregates_and_keeps_day_counts():
    index = pd.DatetimeIndex(["2026-12-01 00:00", "2026-12-01 01:00", "2026-12-02 00:00", "2026-12-02 01:00"], name="timestamp")
    names = [
        "Tolarbag [DPHI-C2AHR Unit, JU (s3)]",
        "Kafrul [DPHI-C2AHR Unit, JU (s4)]",
        "Dhanmondi | Smart Air Bangladesh",
        "Hazaribagh | Smart Air Bangladesh",
    ]
    series = {
        names[0]: pd.Series([20.0, 21.0, 22.0, 23.0], index=index),
        names[1]: pd.Series([21.0, 22.0, 23.0, 24.0], index=index),
        names[2]: pd.Series([10.0, 11.0, 12.0, 13.0], index=index),
        names[3]: pd.Series([11.0, 12.0, 13.0, 14.0], index=index),
    }
    locs = []
    for i, name in enumerate(names):
        base = 10.0 if "Smart Air" in name else 20.0
        comparison = {}
        for horizon in ("24h", "48h"):
            comparison[horizon] = {
                "n": 4,
                "model": {"mae_ug_m3": 2.0 + i},
                "seasonal_mean_baseline": {"mae_ug_m3": 4.0 + i},
                "by_season": {"Winter": {"n": 4, "mae_ug_m3": 2.0 + i}},
            }
        locs.append({"location": name, "hourly_values_in_query": 4, "comparison": comparison})
    report = {"locations": locs, "pooled_results": {}}
    summary = local_openaq_audit.build_local_cache_robustness(
        report, {f"12-{hour}": 10.0 for hour in range(24)}, series,
    )
    assert summary["common_window"]["n_distinct_days"] == 2
    assert summary["common_window"]["n_shared_hour_timestamps"] == 4
    assert summary["common_window"]["networks"]["Smart Air Bangladesh"]["n_monitors"] == 2
    winter = summary["smart_air_by_season"]["24h"]["Winter"]
    assert winter["n_monitor_hours"] == 8
    assert winter["n_days"] == 2
    assert winter["n_monitors"] == 2
    assert winter["seasonal_mean_mae_ug_m3"] == 2.0
    assert summary["bias_controlled"]["status"] == "not_computable_offline"


def test_local_cache_session_blocks_all_network_requests():
    import requests
    with local_openaq_audit._OfflineSession() as session:
        with pytest.raises(requests.ConnectionError, match="Network disabled"):
            session.get("https://api.openaq.org/v3/locations")


def test_compare_sensor_reports_identical_hours_month_counts_baseline_and_site_overlap():
    index = pd.date_range("2023-01-01", periods=24 * 35, freq="h", name="timestamp")
    weather = pd.DataFrame(
        {"era5_temp": 20.0, "era5_rh": 70.0, "era5_ws": 2.0, "era5_wd": 180.0,
         "era5_precip": 0.0, "era5_pressure": 1000.0}, index=index
    )
    monitor = pd.Series(45.0, index=index, name="pm25")
    darussalam = pd.Series(25.0, index=index, name="pm25")
    seasonal = {f"{month}-{hour}": 37.26 for month in range(1, 13) for hour in range(24)}
    result = openaq._compare_sensor(monitor, weather, 24, _Models(), seasonal, darussalam=darussalam)
    assert result is not None
    assert result["n"] == len(index)
    assert sum(result["hours_per_month"].values()) == len(index)
    assert result["seasonal_mean_baseline"]["mae_ug_m3"] > 0
    assert result["paired_daily_block_bootstrap_95pct_ci_model_minus_baseline_mae"][0] <= result["paired_daily_block_bootstrap_95pct_ci_model_minus_baseline_mae"][1]
    assert result["darussalam_overlap_2023_2024"]["monitor_minus_darussalam_bias_ug_m3"] == 20


def test_sensor_hour_values_convert_units_and_monthly_date_window():
    records = [
        {"period": {"datetimeTo": "2023-01-01T01:00:00+06:00"}, "value": 0.05},
        {"period": {"datetimeTo": "2023-02-01T01:00:00+06:00"}, "value": 0.08},
    ]
    series = openaq._hourly_series(records, "mg/m3")
    assert list(series.values) == [50.0, 80.0]
    assert series.index[0].month == 1 and series.index[-1].month == 2


def test_hourly_parser_ignores_zero_readings_and_malformed_or_missing_periods():
    # The AttributeError-prone access was period.get(...) when period was None/string.
    records = [None, {"period": None, "value": 10}, {"period": "bad", "value": 12},
               {"period": {"datetimeTo": "2026-01-01T01:00:00Z"}, "value": 8}]
    parsed = openaq._hourly_series(records, "µg/m³")
    assert len(parsed) == 1
    assert parsed.iloc[0] == 8
    assert openaq._hourly_series([], "µg/m³").empty


def test_sensor_without_datetime_bounds_is_safe_and_reports_missing_metadata_reasons():
    assert openaq._sensor_datetime(None, "datetimeFirst") is None
    assert openaq._sensor_datetime({"id": 1}, "datetimeLast") is None


def test_one_season_only_monitor_can_be_compared_and_pooled():
    index = pd.date_range("2026-01-01", periods=120, freq="h", name="timestamp")
    series = pd.Series(np.linspace(20, 40, len(index)), index=index)
    weather = pd.DataFrame({"era5_temp": 20.0, "era5_rh": 70.0, "era5_ws": 2.0,
                            "era5_wd": 180.0, "era5_precip": 0.0, "era5_pressure": 1000.0}, index=index)
    seasonal = {f"{month}-{hour}": 30.0 for month in range(1, 13) for hour in range(24)}
    comparison = openaq._compare_sensor(series, weather, 24, _Models(), seasonal)
    assert comparison is not None
    assert comparison["n"] > 0
    assert set(comparison["by_season"]) == {"Winter"}
    location = {"location": "Winter only", "_series": series,
                "comparison": {"24h": {"_paired_rows": comparison["_paired_rows"]}}}
    pooled, _ = openaq._pooled_and_spatial([location])
    assert pooled["24h"]["n_monitors"] == 1


def test_fetch_sensor_hours_accepts_empty_year_windows(monkeypatch):
    calls = []

    def fake_get(_session, _path, _key, params, **_kwargs):
        calls.append(params["datetime_from"][:4])
        return {"results": [], "meta": {"found": 0}}

    monkeypatch.setattr(openaq, "_json_get", fake_get)
    rows, audit = openaq._fetch_sensor_hours(None, "mock-only", 72, "2024-12-31T23:59:59Z")
    assert rows == []
    assert calls == ["2023", "2024"]
    assert audit["unique_timestamp_rows"] == 0
    assert audit["incomplete"] is False


def test_mocked_run_keeps_successes_when_report_assembly_raises(monkeypatch):
    class Session:
        def __enter__(self): return self
        def __exit__(self, *_args): return False

    locations = [
        {"id": 1, "name": "zero readings", "coordinates": {"latitude": 23.7, "longitude": 90.4}},
        {"id": 2, "name": "one season, missing sensor dates", "coordinates": {"latitude": 23.7, "longitude": 90.4}},
        {"id": 3, "name": "empty windows", "coordinates": {"latitude": 23.7, "longitude": 90.4}},
        {"id": 4, "name": "also no readings", "coordinates": {"latitude": 23.7, "longitude": 90.4}},
    ]
    winter_index = pd.date_range("2026-01-01", periods=600, freq="h", name="timestamp")
    weather_index = pd.date_range("2025-12-29", "2026-01-31", freq="h", name="timestamp")
    weather_frame = pd.DataFrame({"era5_temp": 20.0, "era5_rh": 70.0, "era5_ws": 2.0,
                                  "era5_wd": 180.0, "era5_precip": 0.0, "era5_pressure": 1000.0},
                                 index=weather_index)

    monkeypatch.setattr(openaq, "_new_session", Session)
    monkeypatch.setattr(openaq, "_find_locations", lambda *_: locations)
    monkeypatch.setattr(openaq, "_location_sensors", lambda _s, _k, loc: [{
        "id": loc["id"] * 10, "parameter": {"name": "pm25", "units": "µg/m³"}
    }])
    monkeypatch.setattr(openaq, "_sensor_detail", lambda *_args, **_kwargs: {})

    def fake_fetch(_session, _key, sensor_id, *_args, **_kwargs):
        if sensor_id == 20:
            rows = [{"period": {"datetimeTo": ts.isoformat()}, "value": 30.0} for ts in winter_index]
        elif sensor_id == 30:
            raise AttributeError("mock malformed location payload")
        else:
            rows = []
        return rows, {"incomplete": False, "truncated": False, "pages": [], "pages_requested": 0,
                      "reported_total_found_by_year": {"2026": {"total_found": len(rows), "incomplete": False}}}

    monkeypatch.setattr(openaq, "_fetch_sensor_hours", fake_fetch)
    monkeypatch.setattr(openaq, "_fetch_historical_forecast_weather", lambda *_: weather_frame)
    monkeypatch.setattr(openaq, "load_live_models", lambda: _Models())
    monkeypatch.setattr(openaq.pd, "read_parquet", lambda *_args, **_kwargs: pd.DataFrame({"pm25": []}))
    monkeypatch.setattr(openaq, "_pooled_and_spatial", lambda *_: (_ for _ in ()).throw(AttributeError("mock assembly fault")))
    report = openaq.run_openaq_comparison("dummy-test-value")

    assert report["status"] == "partial"
    assert len(report["locations"]) == 4
    assert any(location["hourly_values_in_query"] == 600 for location in report["locations"]), __import__("json").dumps(report, default=str)
    successful = next(location for location in report["locations"] if location["sensor_id"] == 20)
    assert successful["sensor_history_first_reason"] == "OpenAQ sensor detail did not include datetimeFirst"
    assert successful["sensor_history_latest_reason"] == "OpenAQ sensor detail did not include datetimeLast"
    assert report["status_block"]["report_assembly_error"]["error_type"] == "AttributeError", report["status_block"]
    assert any(row["error_type"] == "AttributeError" and row["stage"] == "location_fetch"
               for row in report["status_block"]["location_errors"])
    frames = report["status_block"]["report_assembly_error"]["traceback_frames"]
    assert frames and {"file", "line", "function"} <= set(frames[-1])
    assert "locals" not in str(report["status_block"])
    assert "dummy-test-value" not in str(report)


def test_sensor_metadata_reads_nested_open_aq_datetimes():
    sensor = {
        "datetimeFirst": {"utc": "2023-02-03T01:00:00Z", "local": "2023-02-03T07:00:00+06:00"},
        "datetimeLast": {"utc": "2024-04-05T02:00:00Z", "local": "2024-04-05T08:00:00+06:00"},
    }
    assert openaq._sensor_datetime(sensor, "datetimeFirst") == "2023-02-03T07:00:00+06:00"
    assert openaq._sensor_datetime(sensor, "datetimeLast") == "2024-04-05T08:00:00+06:00"


def test_fetch_sensor_hours_pages_until_meta_found_exhausted(monkeypatch):
    calls = []

    def fake_get(session, path, key, params, **kwargs):
        calls.append(params.copy())
        page = params["page"]
        count = 1000 if page == 1 else 2
        return {"meta": {"limit": 1000, "found": 1002, "page": page},
                "results": [{"period": {"datetimeTo": f"2023-01-01T{(i % 24):02d}:00:00Z"}, "value": i}
                            for i in range(count)]}

    monkeypatch.setattr(openaq, "_json_get", fake_get)
    rows, audit = openaq._fetch_sensor_hours(None, "private", 7, "2023-12-31T23:59:59Z")
    assert len(calls) == 2
    assert [call["page"] for call in calls] == [1, 2]
    assert all(call["limit"] == 1000 for call in calls)
    assert audit["reported_total_found"] == 1002
    assert audit["pages_requested"] == 2
    assert audit["truncated"] is False
    assert audit["page_cap_reached"] is False
    assert len(rows) < 1002  # duplicate timestamps are intentionally collapsed, raw count is audited separately
    assert audit["reported_total_found_by_year"]["2023"]["rows_received"] == 1002


def test_fetch_sensor_hours_marks_incomplete_page_sequence_as_truncated(monkeypatch):
    calls = []

    def fake_get(session, path, key, params, **kwargs):
        calls.append(params["page"])
        return {"meta": {"limit": 1000, "found": 1001},
                "results": [{"period": {"datetimeTo": f"2023-01-01T{i % 24:02d}:00:00Z"}, "value": i}
                            for i in range(1000)] if params["page"] == 1 else []}

    monkeypatch.setattr(openaq, "_json_get", fake_get)
    _, audit = openaq._fetch_sensor_hours(None, "private", 8, "2023-12-31T23:59:59Z")
    assert calls == [1, 2]
    assert audit["reported_total_found"] == 1001
    assert audit["truncated"] is True


def test_fetch_sensor_hours_continues_later_years_after_request_failure(monkeypatch):
    import requests

    years = []

    def fake_get(session, path, key, params, **kwargs):
        year = params["datetime_from"][:4]
        years.append(year)
        if year == "2023":
            raise requests.exceptions.RetryError("mock transient exhaustion")
        return {"meta": {"limit": 1000, "found": 1},
                "results": [{"period": {"datetimeTo": f"{year}-01-01T01:00:00Z"}, "value": 10}]}

    monkeypatch.setattr(openaq, "_json_get", fake_get)
    rows, audit = openaq._fetch_sensor_hours(None, "private", 9, "2024-12-31T23:59:59Z")
    assert years == ["2023", "2024"]
    assert len(rows) == 1
    assert audit["incomplete"] is True
    assert audit["reported_total_found_by_year"]["2023"]["error_type"] == "RetryError"
    assert audit["reported_total_found_by_year"]["2024"]["total_found"] == 1
    assert audit["pages"][-1]["year"] == 2024


def test_annual_timeout_falls_back_to_monthly_windows(monkeypatch):
    import requests

    calls = []

    def fake_get(session, path, key, params, **kwargs):
        start = params["datetime_from"]
        calls.append((start, params["datetime_to"], params["page"]))
        if start.startswith("2023-01-01") and params["datetime_to"].startswith("2023-02-28"):
            raise requests.Timeout()
        if start.startswith("2023-02"):
            rows, found = [{"period": {"datetimeTo": "2023-02-01T01:00:00Z"}, "value": 12}], 1
        else:
            rows, found = [], 0
        return {"meta": {"limit": 1000, "found": found}, "results": rows}

    monkeypatch.setattr(openaq, "_json_get", fake_get)
    monkeypatch.setattr(openaq, "_OPENAQ_PACER", type("NoPace", (), {"wait": lambda self: None})())
    rows, audit = openaq._fetch_sensor_hours(None, "auth-canary", 10, "2023-02-28T23:59:59Z",
                                             location="Test monitor", location_number=1, location_total=1,
                                             started_at=0)
    assert len(rows) == 1
    assert len(calls) == 3  # annual timeout, then January and February
    assert audit["monthly_fallback_years"] == [2023]
    assert audit["incomplete"] is False
    assert audit["reported_total_found"] == 1


def test_pooled_bootstrap_keeps_same_day_monitors_in_one_cluster():
    index = pd.DatetimeIndex([
        "2026-01-01 00:00", "2026-01-01 00:00",
        "2026-01-02 00:00", "2026-01-02 00:00",
    ], name="timestamp")
    frame = pd.DataFrame({"actual": [10, 20, 10, 20], "model": [12, 22, 12, 22],
                          "baseline": [15, 25, 15, 25]}, index=index)
    low, high = openaq._clustered_day_ci(frame, draws=300)
    assert low == high == -3.0


def test_pooled_snapshot_builder_adds_seasonal_ci_only_with_two_monitors_and_300_hours():
    index = pd.date_range("2026-01-01", periods=150, freq="h", name="timestamp")
    locations = []
    for name, offset in (("A", 0.0), ("B", 2.0)):
        actual = np.arange(150, dtype=float) + offset
        paired = pd.DataFrame({"actual": actual, "model": actual,
                               "baseline": actual + 2.0}, index=index)
        locations.append({"location": name, "comparison": {"24h": {"_paired_rows": paired}}})
    pooled, _ = openaq._pooled_and_spatial(locations)
    winter = pooled["24h"]["by_season"]["Winter"]
    assert winter["n_monitor_hours"] == 300
    assert winter["n_monitors"] == 2
    assert winter["paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae"] == [-2.0, -2.0]


def test_spatial_bias_spread_uses_only_hours_shared_by_all_monitors():
    index = pd.date_range("2026-01-01", periods=120, freq="h", name="timestamp")
    locations = []
    for name, values, series in (
        ("A", np.arange(60, 180), np.arange(60, 180)),
        ("B", np.arange(80, 200), np.arange(80, 200)),
    ):
        paired = pd.DataFrame({"actual": values, "model": np.full(120, 200.0),
                               "baseline": np.full(120, 190.0)}, index=index)
        locations.append({"location": name, "_series": pd.Series(series, index=index),
                          "comparison": {"24h": {"_paired_rows": paired}}})
    short_index = index[10:60]
    short = pd.DataFrame({"actual": np.arange(10, 60), "model": np.full(50, 200.0),
                          "baseline": np.full(50, 190.0)}, index=short_index)
    locations.append({"location": "C", "_series": pd.Series(np.arange(50), index=short_index),
                      "comparison": {"24h": {"_paired_rows": short}}})
    _, spatial = openaq._pooled_and_spatial(locations)
    horizon = spatial["24h"]
    assert horizon["common_all_monitor_hours"] == 120
    assert len(horizon["monitor_pairs"]) == 1  # pair C is dropped (<100 shared hours)
    assert horizon["monitor_pairs"][0]["shared_hours"] == 120
    assert horizon["monitor_pairs"][0]["mean_difference_a_minus_b_ug_m3"] == -20.0
    assert horizon["monitor_pairs"][0]["correlation"] == 1.0
    assert horizon["pairwise_monitor_mean_spread"]["range_ug_m3"] == 20.0
    assert horizon["pairwise_monitor_mean_spread"]["minimum_monitor_mean_ug_m3"] == 119.5
    assert horizon["pairwise_monitor_mean_spread"]["number_of_monitors"] == 2
    assert horizon["pairwise_monitor_mean_spread"]["qualifying_pair_count"] == 1
    assert horizon["pairwise_monitor_mean_spread"]["minimum_shared_hours"] == 120


def test_seasonal_baseline_deseasonalized_correlation_is_undefined():
    index = pd.date_range("2024-01-01", periods=72, freq="h")
    actual = np.arange(72, dtype=float)
    seasonal = np.asarray([float(ts.month * 10 + ts.hour) for ts in index])
    result = openaq._metric_set(actual, seasonal, index)
    assert result["deseasonalized_correlation"] is None


def test_openaq_json_cache_stores_only_successful_response_without_headers(monkeypatch, tmp_path):
    class Response:
        status_code = 200
        headers = {}

        @staticmethod
        def json():
            return {"results": [{"value": 23.4}]}

        @staticmethod
        def raise_for_status():
            return None

    class Session:
        def __init__(self):
            self.calls = []

        def get(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return Response()

    session = Session()
    monkeypatch.setattr(openaq, "OPENAQ_CACHE_DIR", tmp_path)
    monkeypatch.setattr(openaq, "_OPENAQ_PACER", type("NoPace", (), {"wait": lambda self: None})())
    first = openaq._json_get(session, "sensors/77/hours", "auth-canary", {"page": 1},
                             location="Test", window="2026-01", page=1)
    second = openaq._json_get(session, "sensors/77/hours", "auth-canary", {"page": 1},
                              location="Test", window="2026-01", page=1)
    cache_files = list(tmp_path.glob("*.json"))
    assert first == second == {"results": [{"value": 23.4}]}
    assert len(session.calls) == 1
    assert len(cache_files) == 1
    cached_text = cache_files[0].read_text(encoding="utf-8")
    assert "auth-canary" not in cached_text
    assert "X-API-Key" not in cached_text
    assert session.calls[0][1]["headers"]["X-API-Key"] == "auth-canary"


def test_openaq_retry_logs_safe_context_and_honours_retry_after(monkeypatch, tmp_path, capsys):
    class Response:
        def __init__(self, status, payload=None, headers=None):
            self.status_code = status
            self._payload = payload or {"results": []}
            self.headers = headers or {}

        def json(self):
            return self._payload

        def raise_for_status(self):
            import requests
            raise requests.HTTPError(response=self)

    class Session:
        def __init__(self):
            self.responses = [Response(429, headers={"Retry-After": "3"}), Response(200, {"results": [1]})]

        def get(self, *args, **kwargs):
            return self.responses.pop(0)

    sleeps = []
    monkeypatch.setattr(openaq, "OPENAQ_CACHE_DIR", tmp_path)
    monkeypatch.setattr(openaq, "_OPENAQ_PACER", type("NoPace", (), {"wait": lambda self: None})())
    monkeypatch.setattr(openaq.time, "sleep", lambda seconds: sleeps.append(seconds))
    result = openaq._json_get(Session(), "locations", "auth-canary", {"page": 2},
                              location="Monitor A", window="2026-01", page=2)
    output = capsys.readouterr().out
    assert result == {"results": [1]}
    assert sleeps and sleeps[0] >= 3
    assert "status=429" in output and "retry_after_seconds=3.0" in output
    assert "likely_cause=rate_limit" in output
    assert "Monitor A" in output and "page=2" in output
    assert "auth-canary" not in output


def test_openaq_retry_cap_is_bounded_and_failed_response_is_not_cached(monkeypatch, tmp_path, capsys):
    import requests

    class Response:
        status_code = 503
        headers = {}

        @staticmethod
        def raise_for_status():
            raise requests.HTTPError(response=Response())

    class Session:
        def __init__(self):
            self.calls = 0

        def get(self, *args, **kwargs):
            self.calls += 1
            return Response()

    session = Session()
    monkeypatch.setattr(openaq, "OPENAQ_CACHE_DIR", tmp_path)
    monkeypatch.setattr(openaq, "_OPENAQ_PACER", type("NoPace", (), {"wait": lambda self: None})())
    monkeypatch.setattr(openaq.time, "sleep", lambda _seconds: None)
    with pytest.raises(requests.HTTPError):
        openaq._json_get(session, "sensors/77/hours", "auth-canary", {"page": 9},
                         location="Monitor B", window="2026-01", page=9)
    output = capsys.readouterr().out
    assert session.calls == openaq.OPENAQ_MAX_RETRIES + 1
    assert output.count("status=503") == openaq.OPENAQ_MAX_RETRIES + 1
    assert "likely_cause=server_error" in output
    assert "auth-canary" not in output
    assert not list(tmp_path.glob("*.json"))


def test_request_pacer_enforces_minimum_interval(monkeypatch):
    clock = [10.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(openaq.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(openaq.time, "sleep", sleep)
    pacer = openaq._RequestPacer(0.4)
    pacer.wait()
    clock[0] += 0.1
    pacer.wait()
    assert sleeps == [pytest.approx(0.3)]


def test_refreshed_openaq_snapshot_has_complete_audit_structure_and_no_key_strings():
    import json
    from pathlib import Path
    import re

    report = json.loads((Path(__file__).parents[1] / "reports" / "openaq_comparison.json").read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert len(report["locations"]) == 12
    for location in report["locations"]:
        assert "sensor_history_first" in location and "sensor_history_latest" in location
        assert location["sensor_history_first"] or location.get("sensor_history_first_reason")
        assert location["sensor_history_latest"] or location.get("sensor_history_latest_reason")
        audit = location["pagination"]
        assert isinstance(audit["pages_requested"], int)
        assert isinstance(audit["pages"], list)
        assert isinstance(audit["truncated"], bool)
        assert isinstance(audit["incomplete"], bool)
        assert audit["reported_total_found"] is not None or audit.get("found_total_reason") or audit.get("failure_reason")
        assert audit["incomplete"] is False
        assert audit["truncated"] is False
        assert "hours_per_month" in location
        if audit["incomplete"]:
            assert audit.get("failure_reason") or audit.get("incomplete_years")
            assert any(page.get("error_type") for page in audit["pages"])
    assert set(report["pooled_results"]) == {"24h", "48h"}
    assert set(report["network_group_results"]) == {"24h", "48h"}
    for horizon, group in report["network_group_results"].items():
        assert set(group["networks"]) == {"AirGradient · DPHI-C2AHR", "Smart Air Bangladesh"}
        assert group["networks"]["AirGradient · DPHI-C2AHR"]["n_monitors"] == 6
        assert group["networks"]["AirGradient · DPHI-C2AHR"]["n_monitor_hours"] == 4261
        assert group["networks"]["Smart Air Bangladesh"]["n_monitors"] == 3
        assert group["networks"]["Smart Air Bangladesh"]["n_monitor_hours"] == 13509
        for metric in group["networks"].values():
            assert len(metric["paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae"]) == 2
            assert np.isfinite(metric["mae_difference_model_minus_baseline_ug_m3"])
        levels = group["matched_network_levels"]
        assert levels["cross_network_pair_count"] == 12
        assert levels["network_a_to_b_mean_ratio"] > 1
        assert len(levels["pairwise_monitor_means_on_shared_hours"]) == 12
    robustness = report["local_cache_robustness"]
    assert robustness["common_window"]["n_distinct_days"] == 35
    assert robustness["common_window"]["n_shared_hour_timestamps"] == 809
    assert robustness["common_window"]["forecast_scores_status"] == "not_computable_offline"
    assert robustness["bias_controlled"]["status"] == "not_computable_offline"
    assert robustness["pooled_snapshot_reproduction"]["earlier_snapshot_commit"] == "9602095"
    assert robustness["pooled_snapshot_reproduction"]["earlier_7_monitor_snapshot"]["24h"]["n_monitor_hours"] == 5062
    assert len(robustness["leave_one_monitor_out"]["24h"]["Smart Air Bangladesh"]) == 3
    assert set(robustness["smart_air_by_season"]["24h"]) == {"Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"}
    assert set(report["spatial_offset_analysis"]) == {"24h", "48h"}
    assert all(pair["shared_hours"] >= 100
               for analysis in report["spatial_offset_analysis"].values()
               for pair in analysis["monitor_pairs"])
    for analysis in report["spatial_offset_analysis"].values():
        spread = analysis["pairwise_monitor_mean_spread"]
        assert "status" not in spread
        assert spread["number_of_monitors"] == 9
        assert spread["qualifying_pair_count"] == 30
        assert spread["minimum_shared_hours"] >= 100
        assert spread["maximum_shared_hours"] >= spread["minimum_shared_hours"]
        assert spread["range_ug_m3"] > 0
        assert spread["maximum_monitor_mean_ug_m3"] > spread["minimum_monitor_mean_ug_m3"]
        assert len(spread["pairwise_monitor_means"]) == 60
        assert all(row["shared_hours"] >= 100 and np.isfinite(row["mean_pm25_ug_m3"])
                   for row in spread["pairwise_monitor_means"])
        assert all(np.isfinite(spread[key]) for key in (
            "minimum_monitor_mean_ug_m3", "maximum_monitor_mean_ug_m3", "range_ug_m3"))
        assert spread["monitor_means_on_common_hours_ug_m3"] == {}
    assert all("paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae" in result
               for result in report["pooled_results"].values())
    for pooled in report["pooled_results"].values():
        assert set(pooled["coverage_by_season"]) == {"Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"}
        assert all(season["eligible_for_pooled_ci"] for season in pooled["coverage_by_season"].values())
    assert all("monitor_pairs" in result for result in report["spatial_offset_analysis"].values())
    assert sum(len(location["pagination"]["pages"]) for location in report["locations"]) == 60

    def has_raw_reading_rows(value):
        if isinstance(value, dict):
            keys = set(value)
            if {"period", "value"} <= keys or {"timestamp", "pm25"} <= keys:
                return True
            return any(has_raw_reading_rows(item) for item in value.values())
        if isinstance(value, list):
            return any(has_raw_reading_rows(item) for item in value)
        return False

    assert not has_raw_reading_rows(report)

    def all_strings(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield str(key)
                yield from all_strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from all_strings(item)
        elif isinstance(value, str):
            yield value

    assert not any(re.search(r"\b[a-fA-F0-9]{32,}\b", value) for value in all_strings(report))


def test_app_comparison_renderer_handles_refreshed_and_old_reports(monkeypatch, tmp_path):
    import json
    from contextlib import nullcontext
    from pathlib import Path

    class ColumnConfig:
        @staticmethod
        def NumberColumn(*args, **kwargs):
            return {"args": args, "kwargs": kwargs}
        TextColumn = NumberColumn

    from app import pages

    class FakeStreamlit:
        column_config = ColumnConfig
        def __getattr__(self, name):
            if name == "expander":
                return lambda *args, **kwargs: nullcontext()
            return lambda *args, **kwargs: None

    monkeypatch.setattr(pages, "st", FakeStreamlit())
    monkeypatch.setattr(pages, "ROOT_DIR", tmp_path)
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    source = json.loads((Path(__file__).parents[1] / "reports" / "openaq_comparison.json").read_text(encoding="utf-8"))

    refreshed = report_dir / "openaq_comparison.json"
    refreshed.write_text(json.dumps(source), encoding="utf-8")
    pages._render_openaq_comparison()

    # Older snapshots omit the new coverage, pooled, and spatial fields.
    old = {key: value for key, value in source.items()
           if key not in {"coverage_audit", "pooled_results", "spatial_offset_analysis", "network_group_results"}}
    for location in old["locations"]:
        location.pop("pagination", None)
    refreshed.write_text(json.dumps(old), encoding="utf-8")
    pages._render_openaq_comparison()

    refreshed.unlink()
    pages._render_openaq_comparison()


def test_precompute_without_key_writes_status_only_and_never_key(monkeypatch, tmp_path):
    monkeypatch.setattr(build_openaq_comparison, "get_openaq_api_key", lambda: None)
    monkeypatch.setattr(build_openaq_comparison, "REPORTS_DIR", tmp_path)
    assert build_openaq_comparison.main() == 2
    report = (tmp_path / "openaq_comparison.json").read_text(encoding="utf-8")
    assert '"status": "needs_api_key"' in report
    assert "OPENAQ_API_KEY" in report
    assert "secret" not in report.lower()


def test_builder_does_not_overwrite_report_with_fewer_monitor_hours(monkeypatch, tmp_path, capsys):
    import json

    monkeypatch.setattr(build_openaq_comparison, "get_openaq_api_key", lambda: "auth-canary")
    monkeypatch.setattr(build_openaq_comparison, "REPORTS_DIR", tmp_path)
    existing = {"status": "ok", "locations": [
        {"hourly_values_in_query": 500, "pagination": {"incomplete": False, "truncated": False}},
        {"hourly_values_in_query": 300, "pagination": {"incomplete": False, "truncated": False}},
    ]}
    (tmp_path / "openaq_comparison.json").write_text(json.dumps(existing), encoding="utf-8")
    candidate = {"status": "ok", "locations": [
        {"hourly_values_in_query": 400, "pagination": {"incomplete": False, "truncated": False}},
    ]}
    monkeypatch.setattr(build_openaq_comparison, "run_openaq_comparison", lambda _key: candidate)
    assert build_openaq_comparison.main() == 0
    assert json.loads((tmp_path / "openaq_comparison.json").read_text(encoding="utf-8")) == existing
    assert (tmp_path / "openaq_comparison.candidate.json").exists()
    output = capsys.readouterr().out
    assert "Kept existing report" in output
    assert "auth-canary" not in output
    assert "auth-canary" not in (tmp_path / "openaq_comparison.candidate.json").read_text(encoding="utf-8")


def test_builder_promotes_candidate_with_equal_hours_and_fewer_incomplete_flags(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(build_openaq_comparison, "get_openaq_api_key", lambda: "auth-canary")
    monkeypatch.setattr(build_openaq_comparison, "REPORTS_DIR", tmp_path)
    existing = {"status": "ok", "locations": [
        {"hourly_values_in_query": 300, "pagination": {"incomplete": True, "truncated": False}},
    ]}
    (tmp_path / "openaq_comparison.json").write_text(json.dumps(existing), encoding="utf-8")
    candidate = {"status": "ok", "locations": [
        {"hourly_values_in_query": 300, "pagination": {"incomplete": False, "truncated": False}},
    ]}
    monkeypatch.setattr(build_openaq_comparison, "run_openaq_comparison", lambda _key: candidate)
    assert build_openaq_comparison.main() == 0
    stored = json.loads((tmp_path / "openaq_comparison.json").read_text(encoding="utf-8"))
    assert stored["locations"][0]["pagination"]["incomplete"] is False
    assert not (tmp_path / "openaq_comparison.candidate.json").exists()


def test_committed_weather_source_scorecard_has_all_requested_sources():
    import json
    from pathlib import Path

    path = Path(__file__).parents[1] / "reports" / "operational_daily_weather_validation.json"
    scorecard = json.loads(path.read_text(encoding="utf-8"))["weather_source_scorecard_2024"]
    assert set(scorecard["forecast_past_mixes"]) == {"visit_01:00", "visit_15:00"}
    assert scorecard["explicit_era5"]["horizons"]["24h"]["aggregates"]["daily_mean"]["2024_test"]["n_days"] == 235
    assert scorecard["previous_runs_day1_24h"]["daily_mean"]["2024_test"]["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"][1] > 0
    assert scorecard["forecast_past_mixes"]["visit_01:00"]["24h"]["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"][1] < 0
