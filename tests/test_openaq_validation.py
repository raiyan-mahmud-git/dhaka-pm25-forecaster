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
