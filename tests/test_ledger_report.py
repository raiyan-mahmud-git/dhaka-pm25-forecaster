import pandas as pd

from src.analysis.ledger_report import report_from_frames


def test_report_marks_short_sample_collecting_and_counts_unscored_day():
    dates = pd.date_range("2026-12-01", periods=4, freq="D").strftime("%Y-%m-%d")
    issued = pd.DataFrame([{
        "nominal_slot": "01:00", "target_date_24h": d, "target_date_48h": d,
        "status": "issued", "forecast_24h_mean": 40, "forecast_24h_lower": 20, "forecast_24h_upper": 60,
        "seasonal_24h_mean": 45, "forecast_48h_mean": 42, "forecast_48h_lower": 20,
        "forecast_48h_upper": 60, "seasonal_48h_mean": 45,
    } for d in dates[:3]])
    observed = pd.DataFrame([{
        "target_date": d, "monitor_id": "1", "monitor": "one", "provider": "AirGradient",
        "daily_mean_ug_m3": 50, "valid_hours": 22, "status": "ok",
    } for d in dates])
    report = report_from_frames(issued, observed, draws=20)
    slot = report["horizons"]["24h"]["01:00"]
    assert slot["summaries"]["pooled"]["status"] == "collecting"
    assert slot["summaries"]["pooled"]["days_scored"] == 3
    assert slot["missing_forecast_count"] == 1
    assert slot["coverage_by_month"][0]["flag"] == "fewer_than_20_days"
    assert slot["summaries"]["pooled"]["mae_difference_model_minus_seasonal"] is None


def test_report_clusters_paired_difference_by_day_after_minimum():
    days = pd.date_range("2026-10-01", periods=31, freq="D").strftime("%Y-%m-%d")
    issued = pd.DataFrame([{
        "nominal_slot": "15:00", "target_date_24h": d, "target_date_48h": d,
        "status": "issued", "forecast_24h_mean": 10, "forecast_24h_lower": 0, "forecast_24h_upper": 20,
        "seasonal_24h_mean": 30, "forecast_48h_mean": 12, "forecast_48h_lower": 0,
        "forecast_48h_upper": 20, "seasonal_48h_mean": 30,
    } for d in days])
    observed = pd.DataFrame([{
        "target_date": d, "monitor_id": "1", "monitor": "one", "provider": "Smart Air Bangladesh",
        "daily_mean_ug_m3": 12, "valid_hours": 24, "status": "ok",
    } for d in days])
    report = report_from_frames(issued, observed, draws=30)
    summary = report["horizons"]["24h"]["15:00"]["summaries"]["pooled"]
    assert summary["status"] == "ready"
    assert summary["days_scored"] == 31
    assert summary["mae_difference_model_minus_seasonal"] == -16
    assert len(summary["paired_day_clustered_95pct_ci"]) == 2

