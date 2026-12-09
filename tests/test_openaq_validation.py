import numpy as np
import pandas as pd

from app import openaq_validation as openaq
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


def test_sensor_metadata_reads_nested_open_aq_datetimes():
    sensor = {
        "datetimeFirst": {"utc": "2023-02-03T01:00:00Z", "local": "2023-02-03T07:00:00+06:00"},
        "datetimeLast": {"utc": "2024-04-05T02:00:00Z", "local": "2024-04-05T08:00:00+06:00"},
    }
    assert openaq._sensor_datetime(sensor, "datetimeFirst") == "2023-02-03T07:00:00+06:00"
    assert openaq._sensor_datetime(sensor, "datetimeLast") == "2024-04-05T08:00:00+06:00"


def test_fetch_sensor_hours_pages_until_meta_found_exhausted(monkeypatch):
    calls = []

    def fake_get(session, path, key, params):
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

    def fake_get(session, path, key, params):
        calls.append(params["page"])
        return {"meta": {"limit": 1000, "found": 1001},
                "results": [{"period": {"datetimeTo": f"2023-01-01T{i % 24:02d}:00:00Z"}, "value": i}
                            for i in range(1000)] if params["page"] == 1 else []}

    monkeypatch.setattr(openaq, "_json_get", fake_get)
    _, audit = openaq._fetch_sensor_hours(None, "private", 8, "2023-12-31T23:59:59Z")
    assert calls == [1, 2]
    assert audit["reported_total_found"] == 1001
    assert audit["truncated"] is True


def test_pooled_bootstrap_keeps_same_day_monitors_in_one_cluster():
    index = pd.DatetimeIndex([
        "2026-01-01 00:00", "2026-01-01 00:00",
        "2026-01-02 00:00", "2026-01-02 00:00",
    ], name="timestamp")
    frame = pd.DataFrame({"actual": [10, 20, 10, 20], "model": [12, 22, 12, 22],
                          "baseline": [15, 25, 15, 25]}, index=index)
    low, high = openaq._clustered_day_ci(frame, draws=300)
    assert low == high == -3.0


def test_spatial_bias_spread_uses_only_hours_shared_by_all_monitors():
    index = pd.date_range("2026-01-01", periods=3, freq="h", name="timestamp")
    locations = []
    for name, values, series in (
        ("A", [60, 65, 70], [20, 25, 30]),
        ("B", [80, 85, 90], [40, 45, 50]),
    ):
        paired_index = index[:2]
        paired = pd.DataFrame({"actual": values[:2], "model": [100.0, 100.0],
                               "baseline": [95.0, 95.0]}, index=paired_index)
        locations.append({"location": name, "_series": pd.Series(series, index=index),
                          "comparison": {"24h": {"_paired_rows": paired}}})
    _, spatial = openaq._pooled_and_spatial(locations)
    horizon = spatial["24h"]
    assert horizon["common_all_monitor_hours"] == 2
    assert horizon["model_bias_spread_across_monitors_ug_m3"] == 20.0
    assert horizon["monitor_pairs"][0]["mean_difference_a_minus_b_ug_m3"] == -20.0
    assert horizon["monitor_pairs"][0]["correlation"] == 1.0


def test_seasonal_baseline_deseasonalized_correlation_is_undefined():
    index = pd.date_range("2024-01-01", periods=72, freq="h")
    actual = np.arange(72, dtype=float)
    seasonal = np.asarray([float(ts.month * 10 + ts.hour) for ts in index])
    result = openaq._metric_set(actual, seasonal, index)
    assert result["deseasonalized_correlation"] is None


def test_checked_in_openaq_snapshot_marks_coverage_audit_as_pending():
    import json
    from pathlib import Path

    report = json.loads((Path(__file__).parents[1] / "reports" / "openaq_comparison.json").read_text(encoding="utf-8"))
    assert report["snapshot_audit_status"] == "refresh_required"
    assert report["seasonal_count_row_identification"]["monitor"].startswith("Dhanmondi, Road No. 7")
    assert report["seasonal_count_row_identification"]["counts"] == [1253, 2041, 1782, 519]
    for location in report["locations"]:
        if location["hourly_values_in_query"]:
            assert location["pagination_audit_status"].startswith("not captured")


def test_precompute_without_key_writes_status_only_and_never_key(monkeypatch, tmp_path):
    monkeypatch.setattr(build_openaq_comparison, "get_openaq_api_key", lambda: None)
    monkeypatch.setattr(build_openaq_comparison, "REPORTS_DIR", tmp_path)
    assert build_openaq_comparison.main() == 2
    report = (tmp_path / "openaq_comparison.json").read_text(encoding="utf-8")
    assert '"status": "needs_api_key"' in report
    assert "OPENAQ_API_KEY" in report
    assert "secret" not in report.lower()


def test_committed_weather_source_scorecard_has_all_requested_sources():
    import json
    from pathlib import Path

    path = Path(__file__).parents[1] / "reports" / "operational_daily_weather_validation.json"
    scorecard = json.loads(path.read_text(encoding="utf-8"))["weather_source_scorecard_2024"]
    assert set(scorecard["forecast_past_mixes"]) == {"visit_01:00", "visit_15:00"}
    assert scorecard["explicit_era5"]["horizons"]["24h"]["aggregates"]["daily_mean"]["2024_test"]["n_days"] == 235
    assert scorecard["previous_runs_day1_24h"]["daily_mean"]["2024_test"]["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"][1] > 0
    assert scorecard["forecast_past_mixes"]["visit_01:00"]["24h"]["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"][1] < 0
