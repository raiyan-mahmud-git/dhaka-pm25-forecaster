import json

import pandas as pd

from src.analysis.ledger_report import report_from_frames


def test_report_marks_short_sample_collecting_and_counts_unscored_day():
    dates = pd.date_range("2026-12-01", periods=4, freq="D").strftime("%Y-%m-%d")
    issued = pd.DataFrame([{
        "nominal_slot": "01:00", "target_date_24h": d, "target_date_48h": d,
        "issued_at_local": f"{(pd.Timestamp(d) - pd.Timedelta(days=1)).date()}T01:17:00+06:00",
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
        "issued_at_local": f"{(pd.Timestamp(d) - pd.Timedelta(days=1)).date()}T15:17:00+06:00",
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


def test_report_excludes_manual_keeps_late_and_uses_earliest_issued_row():
    issued = pd.DataFrame([
        {"nominal_slot": "01:00", "issued_at_local": "2026-12-01T01:15:00+06:00", "issued_at_utc": "2026-11-30T19:15:00+00:00", "flags": "manual", "target_date_24h": "2026-12-02", "target_date_48h": "2026-12-03", "status": "issued", "forecast_24h_mean": 999, "seasonal_24h_mean": 0, "forecast_48h_mean": 999, "seasonal_48h_mean": 0, "forecast_24h_lower": 0, "forecast_24h_upper": 1000, "forecast_48h_lower": 0, "forecast_48h_upper": 1000},
        {"nominal_slot": "01:00", "issued_at_local": "2026-12-02T05:00:00+06:00", "issued_at_utc": "2026-12-01T23:00:00+00:00", "flags": "", "target_date_24h": "2026-12-03", "target_date_48h": "2026-12-04", "status": "issued", "forecast_24h_mean": 999, "seasonal_24h_mean": 0, "forecast_48h_mean": 999, "seasonal_48h_mean": 0, "forecast_24h_lower": 0, "forecast_24h_upper": 1000, "forecast_48h_lower": 0, "forecast_48h_upper": 1000},
        {"nominal_slot": "01:00", "issued_at_local": "2026-12-03T01:20:00+06:00", "issued_at_utc": "2026-12-02T19:20:00+00:00", "flags": "", "target_date_24h": "2026-12-04", "target_date_48h": "2026-12-05", "status": "issued", "forecast_24h_mean": 20, "seasonal_24h_mean": 30, "forecast_48h_mean": 20, "seasonal_48h_mean": 30, "forecast_24h_lower": 0, "forecast_24h_upper": 1000, "forecast_48h_lower": 0, "forecast_48h_upper": 1000},
        {"nominal_slot": "01:00", "issued_at_local": "2026-12-03T01:40:00+06:00", "issued_at_utc": "2026-12-02T19:40:00+00:00", "flags": "", "target_date_24h": "2026-12-04", "target_date_48h": "2026-12-05", "status": "issued", "forecast_24h_mean": 40, "seasonal_24h_mean": 30, "forecast_48h_mean": 40, "seasonal_48h_mean": 30, "forecast_24h_lower": 0, "forecast_24h_upper": 1000, "forecast_48h_lower": 0, "forecast_48h_upper": 1000},
    ])
    observed = pd.DataFrame([{"target_date": "2026-12-04", "monitor_id": "1", "provider": "AirGradient", "daily_mean_ug_m3": 20, "status": "ok"}])
    report = report_from_frames(issued, observed, min_days=1, draws=20)
    assert report["excluded_forecasts"] == {"manual": 1}
    slot = report["horizons"]["24h"]["01:00"]
    assert slot["late_count"] == 1
    assert slot["by_issue_delay"]["3_to_8h"]["issued_count"] == 1
    assert slot["summaries"]["pooled"]["monitor_days_scored"] == 1
    assert slot["summaries"]["pooled"]["mae_difference_model_minus_seasonal"] == -10


def test_report_with_only_excluded_rows_counts_missing_forecast_without_error():
    issued = pd.DataFrame([{"nominal_slot": "01:00", "issued_at_utc": "2026-12-01T19:00:00Z", "flags": "manual", "target_date_24h": "2026-12-02", "target_date_48h": "2026-12-03", "status": "issued"}])
    observed = pd.DataFrame([{"target_date": "2026-12-02", "monitor_id": "1", "provider": "AirGradient", "daily_mean_ug_m3": 20, "status": "ok"}])
    report = report_from_frames(issued, observed, draws=10)
    assert report["horizons"]["24h"]["01:00"]["missing_forecast_count"] == 1


def test_report_breaks_out_weather_source_and_aged_snapshot_days():
    days = pd.date_range("2026-11-01", periods=4, freq="D").strftime("%Y-%m-%d")
    issued = pd.DataFrame([{
        "nominal_slot": "15:00", "target_date_24h": day, "target_date_48h": day,
        "issued_at_local": f"{(pd.Timestamp(day) - pd.Timedelta(days=1)).date()}T15:17:00+06:00",
        "status": "issued", "weather_source": "github-weather-snapshot" if index % 2 else "open-meteo-forecast",
        "flags": "snapshot_aged" if index % 2 else "", "forecast_24h_mean": 10,
        "forecast_24h_lower": 0, "forecast_24h_upper": 20, "seasonal_24h_mean": 15,
        "forecast_48h_mean": 12, "forecast_48h_lower": 0, "forecast_48h_upper": 20,
        "seasonal_48h_mean": 15,
    } for index, day in enumerate(days)])
    observed = pd.DataFrame([{
        "target_date": day, "monitor_id": "1", "provider": "AirGradient",
        "daily_mean_ug_m3": 12, "status": "ok",
    } for day in days])
    report = report_from_frames(issued, observed, min_days=1, draws=10)
    section = report["horizons"]["24h"]["15:00"]
    assert section["by_weather_source"]["open-meteo-forecast"]["days_scored"] == 2
    assert section["by_weather_source"]["github-weather-snapshot"]["days_scored"] == 2
    assert section["by_snapshot_age"]["snapshot_aged"]["days_scored"] == 2
    assert section["by_snapshot_age"]["fresh"]["days_scored"] == 2
    assert report["aged_snapshot_forecasts"] == 2


def test_report_counts_inference_failures_as_nonissued():
    issued = pd.DataFrame([{
        "nominal_slot": "01:00", "issued_at_local": "2026-12-01T01:17:00+06:00",
        "status": "inference_failed", "flags": "", "target_date_24h": "2026-12-02",
        "target_date_48h": "2026-12-03",
    }])
    observed = pd.DataFrame([{"target_date": "2026-12-02", "monitor_id": "1", "provider": "AirGradient", "daily_mean_ug_m3": 20, "status": "ok"}])
    report = report_from_frames(issued, observed, draws=10)
    assert report["inference_failed_count"] == 1
    assert report["issue_status_counts"]["inference_failed"] == 1
    assert report["horizons"]["24h"]["01:00"]["missing_forecast_count"] == 1


def test_report_48h_missed_slots_uses_48h_target_date():
    issued = pd.DataFrame([
        {
            "nominal_slot": "01:00",
            "issued_at_local": "2026-12-01T01:17:00+06:00",
            "issued_at_utc": "2026-11-30T19:17:00+00:00",
            "status": "issued", "flags": "",
            "target_date_24h": "2026-12-02",
            "target_date_48h": "2026-12-03",
            "forecast_24h_mean": 10, "seasonal_24h_mean": 20,
            "forecast_24h_lower": 0, "forecast_24h_upper": 30,
            "forecast_48h_mean": 10, "seasonal_48h_mean": 20,
            "forecast_48h_lower": 0, "forecast_48h_upper": 30,
        },
        {
            "nominal_slot": "01:00",
            "issued_at_local": "2026-12-02T01:17:00+06:00",
            "issued_at_utc": "2026-12-01T19:17:00+00:00",
            "status": "issued", "flags": "",
            "target_date_24h": "",  # missing 24h target date, valid 48h target date
            "target_date_48h": "2026-12-04",
            "forecast_24h_mean": 10, "seasonal_24h_mean": 20,
            "forecast_24h_lower": 0, "forecast_24h_upper": 30,
            "forecast_48h_mean": 10, "seasonal_48h_mean": 20,
            "forecast_48h_lower": 0, "forecast_48h_upper": 30,
        },
        {
            "nominal_slot": "01:00",
            "issued_at_local": "2026-12-03T01:17:00+06:00",
            "issued_at_utc": "2026-12-02T19:17:00+00:00",
            "status": "issued", "flags": "",
            "target_date_24h": "2026-12-04",
            "target_date_48h": "2026-12-05",
            "forecast_24h_mean": 10, "seasonal_24h_mean": 20,
            "forecast_24h_lower": 0, "forecast_24h_upper": 30,
            "forecast_48h_mean": 10, "seasonal_48h_mean": 20,
            "forecast_48h_lower": 0, "forecast_48h_upper": 30,
        },
    ])
    observed = pd.DataFrame([
        {"target_date": d, "monitor_id": "1", "provider": "AirGradient", "daily_mean_ug_m3": 12, "status": "ok"}
        for d in ("2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05")
    ])
    as_of = pd.Timestamp("2026-12-03T10:00:00+00:00").to_pydatetime()
    report = report_from_frames(issued, observed, min_days=1, draws=10, as_of=as_of)
    # 24h is missing 2026-12-03 (blank target_date_24h), while all three 48h slots are present
    assert report["horizons"]["24h"]["01:00"]["missed_slot_count"] == 1
    assert report["horizons"]["48h"]["01:00"]["missed_slot_count"] == 0


def test_report_deduplicates_observed_on_target_date_and_monitor_id_keeping_latest():
    issued = pd.DataFrame([{
        "nominal_slot": "01:00",
        "issued_at_local": "2026-12-01T01:17:00+06:00",
        "issued_at_utc": "2026-11-30T19:17:00+00:00",
        "status": "issued", "flags": "",
        "target_date_24h": "2026-12-02", "target_date_48h": "2026-12-03",
        "forecast_24h_mean": 20, "seasonal_24h_mean": 30,
        "forecast_24h_lower": 0, "forecast_24h_upper": 50,
        "forecast_48h_mean": 20, "seasonal_48h_mean": 30,
        "forecast_48h_lower": 0, "forecast_48h_upper": 50,
    }])
    observed = pd.DataFrame([
        {"target_date": "2026-12-02", "monitor_id": "1", "provider": "AirGradient", "daily_mean_ug_m3": 999, "valid_hours": 18, "status": "ok"},
        {"target_date": "2026-12-02", "monitor_id": 1, "provider": "AirGradient", "daily_mean_ug_m3": 20, "valid_hours": 24, "status": "ok"},
    ])
    report = report_from_frames(issued, observed, min_days=1, draws=10)
    pooled = report["horizons"]["24h"]["01:00"]["summaries"]["pooled"]
    assert pooled["monitor_days_scored"] == 1
    assert pooled["mae_difference_model_minus_seasonal"] == -10.0


def test_report_handles_nan_delta_and_serializes_strict_json():
    issued = pd.DataFrame([{
        "nominal_slot": "01:00",
        "issued_at_local": "2026-12-01T01:17:00+06:00",
        "issued_at_utc": "2026-11-30T19:17:00+00:00",
        "status": "issued", "flags": "",
        "target_date_24h": "2026-12-02", "target_date_48h": "2026-12-03",
        "forecast_24h_mean": 20, "seasonal_24h_mean": 30,
        "forecast_24h_lower": 0, "forecast_24h_upper": 50,
        "forecast_48h_mean": 20, "seasonal_48h_mean": 30,
        "forecast_48h_lower": 0, "forecast_48h_upper": 50,
    }])
    observed = pd.DataFrame([
        {"target_date": "2026-12-02", "monitor_id": "1", "provider": "AirGradient", "daily_mean_ug_m3": float("nan"), "valid_hours": 24, "status": "ok"},
    ])
    report = report_from_frames(issued, observed, min_days=1, draws=10)
    encoded = json.dumps(report, allow_nan=False)
    assert encoded
    pooled = report["horizons"]["24h"]["01:00"]["summaries"]["pooled"]
    assert pooled["monitor_days_scored"] == 0
    assert pooled["mae_difference_model_minus_seasonal"] is None

