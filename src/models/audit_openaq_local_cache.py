"""Add aggregate-only robustness summaries from the ignored OpenAQ response cache.

This command performs no network requests and needs no OpenAQ credential. It
fails closed if a report's measurement rows are missing from the local cache.
Only coverage counts and aggregate metrics are written back to the report.
"""
from __future__ import annotations

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import requests

from app import openaq_validation as oa
from src.config import MODELS_DIR, REPORTS_DIR


class _OfflineSession(requests.Session):
    def get(self, url, *args, **kwargs):  # pragma: no cover - exercised by cache-miss test
        raise requests.ConnectionError("Network disabled: this audit reads local cache only")


def _seasonal_metrics(report: dict, series_by_name: dict[str, pd.Series],
                      seasonal_means: dict[str, float]) -> dict[str, dict]:
    from src.features.build_features import get_season_name

    result: dict[str, dict] = {}
    locations = {row["location"]: row for row in report.get("locations", [])}
    for horizon in ("24h", "48h"):
        result[horizon] = {}
        for season in ("Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"):
            model_abs_sum = 0.0
            model_hours = 0
            model_monitors: set[str] = set()
            actual_values: list[float] = []
            baseline_values: list[float] = []
            season_days: set[pd.Timestamp] = set()
            for name, series in series_by_name.items():
                if oa._network_label(name) != "Smart Air Bangladesh":
                    continue
                location = locations[name]
                model_metric = ((location.get("comparison") or {}).get(horizon) or {}).get("by_season", {}).get(season)
                if model_metric:
                    n = int(model_metric["n"])
                    model_abs_sum += n * float(model_metric["mae_ug_m3"])
                    model_hours += n
                    model_monitors.add(name)
                selected = series.loc[[get_season_name(ts.month) == season for ts in series.index]]
                season_days.update(ts.normalize() for ts in selected.index)
                for timestamp, actual in selected.items():
                    baseline = seasonal_means.get(f"{timestamp.month}-{timestamp.hour}")
                    if baseline is not None and np.isfinite(float(baseline)):
                        actual_values.append(float(actual))
                        baseline_values.append(float(baseline))
            if model_hours or actual_values:
                if model_hours != len(actual_values):
                    raise ValueError(
                        f"Cached target rows ({len(actual_values)}) do not match scored rows "
                        f"({model_hours}) for Smart Air Bangladesh {season} {horizon}."
                    )
                model_mae = model_abs_sum / model_hours if model_hours else None
                baseline_mae = float(np.mean(np.abs(np.asarray(baseline_values) - np.asarray(actual_values))) ) if actual_values else None
                result[horizon][season] = {
                    "n_monitor_hours": model_hours,
                    "n_days": len(season_days),
                    "n_monitors": len(model_monitors),
                    "model_mae_ug_m3": model_mae,
                    "seasonal_mean_mae_ug_m3": baseline_mae,
                    "mae_difference_model_minus_baseline_ug_m3": model_mae - baseline_mae if model_mae is not None and baseline_mae is not None else None,
                    "confidence_interval_status": "not_computed_from_local_aggregate_report",
                }
    return result


def build_local_cache_robustness(report: dict, seasonal_means: dict[str, float],
                                 series_by_name: dict[str, pd.Series]) -> dict[str, Any]:
    """Summarize common-window coverage, LOO points, and seasonal scores."""
    groups = {"AirGradient · DPHI-C2AHR": {}, "Smart Air Bangladesh": {}}
    locations = {row["location"]: row for row in report.get("locations", [])}
    for name, series in series_by_name.items():
        label = oa._network_label(name)
        if label in groups and not series.empty:
            groups[label][name] = series

    timestamp_sets = {label: set().union(*(set(series.index) for series in items.values())) if items else set()
                      for label, items in groups.items()}
    shared_timestamps = timestamp_sets["AirGradient · DPHI-C2AHR"] & timestamp_sets["Smart Air Bangladesh"]
    shared_days_by_group = {
        label: set().union(*(set(ts.normalize() for ts in series.index) for series in items.values()))
        if items else set()
        for label, items in groups.items()
    }
    shared_days = shared_days_by_group["AirGradient · DPHI-C2AHR"] & shared_days_by_group["Smart Air Bangladesh"]
    common_by_network = {}
    for label, items in groups.items():
        rows_in_common_days = 0
        days_with_data: set[pd.Timestamp] = set()
        monitors_with_data = 0
        for series in items.values():
            selected = series.loc[[ts.normalize() in shared_days for ts in series.index]]
            rows_in_common_days += len(selected)
            if not selected.empty:
                monitors_with_data += 1
                days_with_data.update(ts.normalize() for ts in selected.index)
        common_by_network[label] = {
            "n_monitor_hours": rows_in_common_days,
            "n_distinct_days": len(days_with_data),
            "n_monitors": monitors_with_data,
        }

    leave_one_out = {}
    for horizon in ("24h", "48h"):
        leave_one_out[horizon] = {}
        for label, items in groups.items():
            member_rows = [locations[name] for name in items if (locations[name].get("comparison") or {}).get(horizon)]
            total_hours = sum(int(row.get("hourly_values_in_query", 0) or 0) for row in member_rows)
            entries = []
            for omitted in member_rows:
                retained = [row for row in member_rows if row["location"] != omitted["location"]]
                hours = sum(int(row["comparison"][horizon]["n"]) for row in retained)
                if not hours:
                    continue
                model_mae = sum(row["comparison"][horizon]["n"] * row["comparison"][horizon]["model"]["mae_ug_m3"] for row in retained) / hours
                baseline_mae = sum(row["comparison"][horizon]["n"] * row["comparison"][horizon]["seasonal_mean_baseline"]["mae_ug_m3"] for row in retained) / hours
                entries.append({
                    "omitted_monitor": omitted["location"],
                    "omitted_hour_share_pct": 100.0 * int(omitted.get("hourly_values_in_query", 0) or 0) / total_hours if total_hours else None,
                    "n_monitor_hours": hours,
                    "n_monitors": len(retained),
                    "model_mae_ug_m3": model_mae,
                    "seasonal_mean_mae_ug_m3": baseline_mae,
                    "mae_difference_model_minus_baseline_ug_m3": model_mae - baseline_mae,
                    "confidence_interval_status": "not_computed_from_local_aggregate_report",
                })
            leave_one_out[horizon][label] = entries

    timestamps = pd.DatetimeIndex(sorted(shared_timestamps))
    return {
        "data_source": "gitignored data/cache/openaq responses and checked-in aggregate comparison report; no network requests",
        "common_window": {
            "window_start": min(shared_days).isoformat() if shared_days else None,
            "window_end": max(shared_days).isoformat() if shared_days else None,
            "n_distinct_days": len(shared_days),
            "n_shared_hour_timestamps": len(timestamps),
            "networks": common_by_network,
            "forecast_scores_status": "not_computable_offline",
            "forecast_scores_reason": "The local cache has OpenAQ measurements but no hourly 2026 Historical Forecast weather or saved per-hour model predictions for the shared-date window.",
        },
        "bias_controlled": {
            "status": "not_computable_offline",
            "reason": "Recentered per-monitor MAE needs the hourly model and baseline errors; the checked-in report retains only aggregate MAE and bias, and no matching 2026 weather/prediction series is cached.",
        },
        "leave_one_monitor_out": leave_one_out,
        "smart_air_by_season": _seasonal_metrics(report, series_by_name, seasonal_means),
    }


def main() -> int:
    report_path = REPORTS_DIR / "openaq_comparison.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    metrics = json.loads((MODELS_DIR / "live_metrics.json").read_text(encoding="utf-8"))
    end = report["comparison_period"].split(" through ")[-1]
    series_by_name = {}
    oa.OPENAQ_MAX_RETRIES = 0
    with _OfflineSession() as session, redirect_stdout(StringIO()):
        locations = report.get("locations", [])
        for location_number, location in enumerate(locations, start=1):
            sensor_id = location.get("sensor_id")
            if sensor_id is None:
                continue
            unit = location.get("units") or "µg/m³"
            rows, _ = oa._fetch_sensor_hours(
                session, "", int(sensor_id), f"{end}T23:59:59Z",
                location=str(location.get("location", "cached monitor")), unit=unit,
                location_number=location_number, location_total=len(locations),
            )
            series = oa._hourly_series(rows, unit)
            expected = int(location.get("hourly_values_in_query", 0) or 0)
            if len(series) != expected:
                raise RuntimeError(
                    f"Local cache coverage mismatch for {location.get('location')}: "
                    f"cached={len(series)}, report={expected}; report not changed."
                )
            if not series.empty:
                series_by_name[str(location["location"])] = series

    summary = build_local_cache_robustness(report, metrics["fallback_seasonal_mean_by_month_hour"], series_by_name)
    current_snapshot = {}
    for horizon, metric in report.get("pooled_results", {}).items():
        ci = metric["paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae"]
        current_snapshot[horizon] = {
            "n_monitor_hours": metric["n_monitor_hours"], "n_monitors": metric["n_monitors"],
            "mae_difference_model_minus_baseline_ug_m3": metric["model"]["mae_ug_m3"] - metric["seasonal_mean_baseline"]["mae_ug_m3"],
            "paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae": ci,
        }
    prior_snapshot = {}
    try:
        old_text = subprocess.check_output(
            ["git", "show", "9602095:reports/openaq_comparison.json"],
            text=True, encoding="utf-8",
        )
        old_report = json.loads(old_text)
        for horizon, metric in old_report.get("pooled_results", {}).items():
            ci = metric["paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae"]
            prior_snapshot[horizon] = {
                "n_monitor_hours": metric["n_monitor_hours"], "n_monitors": metric["n_monitors"],
                "mae_difference_model_minus_baseline_ug_m3": metric["model"]["mae_ug_m3"] - metric["seasonal_mean_baseline"]["mae_ug_m3"],
                "paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae": ci,
            }
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        prior_snapshot = {}
    summary["pooled_snapshot_reproduction"] = {
        "current_9_monitor_snapshot": current_snapshot,
        "earlier_7_monitor_snapshot": prior_snapshot,
        "earlier_snapshot_commit": "9602095" if prior_snapshot else None,
        "interpretation": "The prior values are confirmed from the committed 7-monitor report snapshot, not freshly refitted or rescored from hourly historical forecast inputs.",
    }
    report["local_cache_robustness"] = summary
    temp_path = report_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp_path.replace(report_path)
    print("Updated aggregate-only OpenAQ robustness section from local cache; network requests: 0.")
    print("Summary contains no hourly readings or timestamps series.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
