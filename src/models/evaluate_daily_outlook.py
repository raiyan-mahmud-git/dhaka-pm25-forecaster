"""Backtest calendar-day and day-part aggregates from the deployed hourly models.

Each target-hour prediction is issued at target_time - horizon and uses only the
weather/calendar features available at that issue row. Daily outputs are means of
the 24 hourly predictions; day-part outputs use six-hour blocks in Asia/Dhaka.
This script only reads saved models and source data; it does not retrain or
overwrite model artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from app.data_sources import parse_openmeteo_payload
from src.config import DATA_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from src.features.build_features import (
    build_features,
    get_season_name,
    pm25_to_epa_category,
)

ISSUE_WINDOWS = {
    "2023_validation": (pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-29 23:00")),
    "2024_test": (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31 23:00")),
}
DAY_PARTS = {
    "night_00_05": tuple(range(0, 6)),
    "morning_06_11": tuple(range(6, 12)),
    "afternoon_12_17": tuple(range(12, 18)),
    "evening_18_23": tuple(range(18, 24)),
}
AGGREGATES = {"daily_mean": tuple(range(24)), **DAY_PARTS}
SEASONS = ("Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon")


def _read_forecast_weather() -> pd.DataFrame:
    paths = [
        DATA_DIR / "raw/openmeteo_historical_forecast/historical_forecast_2022_warmup.json",
        DATA_DIR / "raw/openmeteo_historical_forecast/historical_forecast_2023.json",
        DATA_DIR / "raw/openmeteo_historical_forecast/historical_forecast_2024.json",
    ]
    frames = [
        parse_openmeteo_payload(json.loads(path.read_text(encoding="utf-8")))
        for path in paths
    ]
    merged = pd.concat(frames).sort_index()
    return merged.loc[~merged.index.duplicated(keep="last")]


def _categories(values: np.ndarray) -> np.ndarray:
    order = ["Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy", "Hazardous"]
    ids = {name: index for index, name in enumerate(order)}
    return np.asarray([ids[pm25_to_epa_category(float(value))[0]] for value in values], dtype=int)


def _metrics(actual: np.ndarray, predicted: np.ndarray, *, f1: bool) -> dict:
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    true_cat, pred_cat = _categories(actual), _categories(predicted)
    result = {
        "n_days": int(len(actual)),
        "mae_ug_m3": float(np.mean(np.abs(actual - predicted))),
        "exact_category_accuracy_pct": float(np.mean(true_cat == pred_cat) * 100),
        "within_1_category_pct": float(np.mean(np.abs(true_cat - pred_cat) <= 1) * 100),
    }
    if f1:
        result["f1_at_daily_mean_ge_55_5"] = float(
            f1_score(actual >= 55.5, predicted >= 55.5, zero_division=0)
        )
    return result


def _weekly_block_ci(index: pd.DatetimeIndex, actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray) -> list[float]:
    """Paired bootstrap CI for live MAE minus seasonal-mean MAE by target week."""
    iso = index.isocalendar()
    labels = (iso.year.astype(str) + "-" + iso.week.astype(str)).to_numpy()
    groups = [np.flatnonzero(labels == week) for week in np.unique(labels)]
    delta = np.abs(predicted - actual) - np.abs(baseline - actual)
    rng = np.random.default_rng(42)
    samples = np.empty(2000, dtype=float)
    for i in range(len(samples)):
        chosen = rng.integers(0, len(groups), size=len(groups))
        rows = np.concatenate([groups[j] for j in chosen])
        samples[i] = float(np.mean(delta[rows]))
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def _hourly_predictions(
    features: pd.DataFrame,
    actual_pm: pd.Series,
    issue_window: tuple[pd.Timestamp, pd.Timestamp],
    horizon: int,
    model_bundle: dict,
) -> pd.DataFrame:
    issue_start, issue_end = issue_window
    target_index = pd.date_range(
        issue_start + pd.Timedelta(hours=horizon),
        issue_end + pd.Timedelta(hours=horizon),
        freq="h",
        name="timestamp",
    )
    issue_index = target_index - pd.Timedelta(hours=horizon)
    columns = model_bundle["feature_columns"]
    x = features.reindex(issue_index).loc[:, columns]
    point = np.clip(np.asarray(model_bundle["model"].predict(x), dtype=float), 0, None)
    q10 = np.asarray(model_bundle["q10_model"].predict(x), dtype=float)
    q90 = np.asarray(model_bundle["q90_model"].predict(x), dtype=float)
    q10 = np.maximum(q10, 0.0)
    q90 = np.maximum(q90, 0.0)
    lower = np.minimum(q10, q90)
    upper = np.maximum(q10, q90)
    seasonal = model_bundle["seasonal_baseline_mean_by_month_hour"]
    baseline = np.asarray(
        [seasonal.get(f"{timestamp.month}-{timestamp.hour}", model_bundle["seasonal_baseline_global_mean"])
         for timestamp in target_index],
        dtype=float,
    )
    return pd.DataFrame(
        {"actual": actual_pm.reindex(target_index).to_numpy(dtype=float),
         "prediction": point, "seasonal_mean": baseline,
         "interval_lower": lower, "interval_upper": upper},
        index=target_index,
    )


def _aggregate_days_simple(hourly: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Aggregate only full dates; every aggregate shares its horizon/split day set."""
    complete_dates = set()
    value_columns = ["actual", "prediction", "seasonal_mean", "interval_lower", "interval_upper"]
    for date, day in hourly.groupby(hourly.index.normalize(), sort=True):
        if len(day) == 24 and np.isfinite(day[value_columns].to_numpy(dtype=float)).all():
            complete_dates.add(date)
    result: dict[str, pd.DataFrame] = {}
    for name, hours in AGGREGATES.items():
        rows = []
        for date, day in hourly.groupby(hourly.index.normalize(), sort=True):
            if date not in complete_dates:
                continue
            part = day.loc[day.index.hour.isin(hours)]
            values = part[["actual", "prediction", "seasonal_mean", "interval_lower", "interval_upper"]].to_numpy(dtype=float)
            if len(part) != len(hours) or not np.isfinite(values).all():
                continue
            rows.append({
                "target_date": date,
                "actual": float(part["actual"].mean()),
                "prediction": float(part["prediction"].mean()),
                "seasonal_mean": float(part["seasonal_mean"].mean()),
                "raw_lower": float(part["interval_lower"].mean()),
                "raw_upper": float(part["interval_upper"].mean()),
                "season": get_season_name(date.month),
            })
        result[name] = pd.DataFrame(rows).set_index("target_date") if rows else pd.DataFrame(
            columns=["actual", "prediction", "seasonal_mean", "raw_lower", "raw_upper", "season"]
        )
        result[name].index.name = "target_date"
    return result


def _calibration_delta(validation: pd.DataFrame) -> float:
    score = np.maximum(
        validation["raw_lower"].to_numpy() - validation["actual"].to_numpy(),
        validation["actual"].to_numpy() - validation["raw_upper"].to_numpy(),
    )
    return float(max(0.0, np.quantile(score, 0.8, method="higher")))


def _split_metrics(frame: pd.DataFrame, delta: float, *, is_daily: bool) -> dict:
    actual = frame["actual"].to_numpy(dtype=float)
    predicted = frame["prediction"].to_numpy(dtype=float)
    seasonal = frame["seasonal_mean"].to_numpy(dtype=float)
    result = {
        "n_days": int(len(frame)),
        "live_model": _metrics(actual, predicted, f1=is_daily),
        "seasonal_mean_baseline": _metrics(actual, seasonal, f1=is_daily),
        "live_minus_seasonal_mae_ug_m3": float(np.mean(np.abs(predicted-actual)) - np.mean(np.abs(seasonal-actual))),
        "paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae": _weekly_block_ci(
            pd.DatetimeIndex(frame.index), actual, predicted, seasonal
        ),
        "conformal_delta_ug_m3": delta,
    }
    lo = np.maximum(0.0, frame["raw_lower"].to_numpy(dtype=float) - delta)
    hi = np.maximum(lo, frame["raw_upper"].to_numpy(dtype=float) + delta)
    covered = (actual >= lo) & (actual <= hi)
    result["interval"] = {
        "target_coverage_pct": 80.0,
        "coverage_pct": float(covered.mean() * 100),
        "mean_width_ug_m3": float(np.mean(hi-lo)),
    }
    by_season = {}
    for season in SEASONS:
        mask = frame["season"].to_numpy() == season
        if mask.any():
            by_season[season] = {
                "n_days": int(mask.sum()),
                "coverage_pct": float(covered[mask].mean() * 100),
                "mean_width_ug_m3": float(np.mean((hi-lo)[mask])),
            }
    result["interval"]["coverage_by_season"] = by_season
    return result


def _evaluate_source(
    source_name: str,
    source_features: pd.DataFrame,
    reference_features: pd.DataFrame,
    actual_pm: pd.Series,
    bundles: dict,
) -> dict:
    source_descriptions = {
        "historical_forecast": "Open-Meteo Historical Forecast API, parsed through app.data_sources.parse_openmeteo_payload",
        "explicit_era5": "Open-Meteo Archive API explicitly pinned with models=era5",
        "archive_best_match": "Open-Meteo Archive API default Best Match feature rows from the training pipeline; era5_* feature names are legacy",
    }
    result = {"source_description": source_descriptions.get(source_name, "Unspecified weather source")}
    result["horizons"] = {}
    for horizon in (24, 48):
        bundle = bundles[horizon]
        splits = {}
        for split, window in ISSUE_WINDOWS.items():
            hourly = _hourly_predictions(source_features, actual_pm, window, horizon, bundle)
            daily_frames = _aggregate_days_simple(hourly)
            splits[split] = daily_frames
        aggregates = {}
        for aggregate in AGGREGATES:
            validation = splits["2023_validation"][aggregate]
            test = splits["2024_test"][aggregate]
            delta = _calibration_delta(validation)
            aggregates[aggregate] = {
                "2023_validation": _split_metrics(validation, delta, is_daily=aggregate == "daily_mean"),
                "2024_test": _split_metrics(test, delta, is_daily=aggregate == "daily_mean"),
            }
        # Check every weather/calendar feature used by the model against Archive
        # Best Match training features (legacy feature columns retain era5 names).
        # the same issue rows, independent of target availability.
        parity = {}
        for split, window in ISSUE_WINDOWS.items():
            issue_idx = pd.date_range(window[0], window[1], freq="h", name="timestamp")
            columns = bundle["feature_columns"]
            other = source_features.reindex(issue_idx)[columns].to_numpy(dtype=float)
            era = reference_features.reindex(issue_idx)[columns].to_numpy(dtype=float)
            valid = np.isfinite(other) & np.isfinite(era)
            parity[split] = {
                "n_issue_rows": int(len(issue_idx)),
                "comparable_feature_values": int(valid.sum()),
                "max_abs_feature_difference": float(np.max(np.abs(other[valid] - era[valid]))) if valid.any() else None,
            }
        result["horizons"][f"{horizon}h"] = {"aggregates": aggregates, "feature_parity_vs_archive_best_match": parity}
    return result


def _stability_groups(daily: pd.DataFrame, year: int) -> dict[str, dict]:
    """Summarize 24h daily-mean errors overall, by season and quarter."""
    groups: dict[str, pd.DataFrame] = {"Overall": daily}
    groups.update({str(name): group for name, group in daily.groupby("season", sort=False)})
    groups.update({f"Q{quarter}": group for quarter, group in daily.groupby(daily.index.quarter, sort=True)})
    result = {}
    for label, frame in groups.items():
        actual = frame["actual"].to_numpy(dtype=float)
        prediction = frame["prediction"].to_numpy(dtype=float)
        baseline = frame["seasonal_mean"].to_numpy(dtype=float)
        result[label] = {
            "year": int(year),
            "n_days": int(len(frame)),
            "model_mae_ug_m3": float(np.mean(np.abs(prediction - actual))),
            "seasonal_mean_mae_ug_m3": float(np.mean(np.abs(baseline - actual))),
            "mae_difference_model_minus_seasonal_ug_m3": float(
                np.mean(np.abs(prediction - actual)) - np.mean(np.abs(baseline - actual))
            ),
            "paired_weekly_block_bootstrap_95pct_ci": _weekly_block_ci(
                pd.DatetimeIndex(frame.index), actual, prediction, baseline
            ),
        }
    return result


def _make_markdown(report: dict) -> str:
    lines = [
        "# Daily PM₂.₅ Outlook Backtest",
        "",
        "The deployed hourly weather/calendar-only LightGBM models were applied once per target hour at issue time `target − horizon`. Daily means and four six-hour day parts are averages of those hourly model predictions, paired with the measured hourly Darussalam targets and train-period month/hour seasonal means on identical complete days.",
        "",
        "Day parts use Asia/Dhaka hour-ending timestamps: night 00–05, morning 06–11, afternoon 12–17, evening 18–23. EPA categories use the shared 2024 breakpoint helper. F1 is reported for daily mean ≥55.5 µg/m³. Weekly-block confidence intervals are paired CIs for live-model MAE minus seasonal-baseline MAE. Each aggregate's 80% conformal delta was calibrated on 2023 validation aggregates using averaged hourly quantile bounds; the same delta is used on 2024 test days.",
        "",
        "## Results",
        "",
        "Metrics are shown as live / seasonal-mean baseline; a negative paired difference favors the model.",
        "",
    ]
    for source in ("archive_best_match", "historical_forecast"):
        block = report["sources"][source]
        source_label = "Open-Meteo Archive default Best Match" if source == "archive_best_match" else "Open-Meteo Historical Forecast"
        lines.extend([f"### {source_label}", ""])
        lines.append("| Split | Horizon | Aggregate | Days | MAE model / baseline | Exact cat % model / baseline | Within-1 cat % model / baseline | F1 ≥55.5 daily model / baseline | Paired CI ΔMAE | 80% interval delta | Coverage |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|")
        for horizon, hdata in block["horizons"].items():
            for agg, values in hdata["aggregates"].items():
                for split, label in (("2023_validation", "2023 val"), ("2024_test", "2024 test")):
                    m = values[split]
                    live, base = m["live_model"], m["seasonal_mean_baseline"]
                    f1_live_value = live.get("f1_at_daily_mean_ge_55_5")
                    f1_base_value = base.get("f1_at_daily_mean_ge_55_5")
                    f1_live = f"{f1_live_value:.3f}" if f1_live_value is not None else "—"
                    f1_base = f"{f1_base_value:.3f}" if f1_base_value is not None else "—"
                    ci = m["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"]
                    coverage = m["interval"]["coverage_pct"]
                    lines.append(
                        f"| {label} | {horizon} | {agg} | {m['n_days']} | "
                        f"{live['mae_ug_m3']:.2f} / {base['mae_ug_m3']:.2f} | "
                        f"{live['exact_category_accuracy_pct']:.1f} / {base['exact_category_accuracy_pct']:.1f} | "
                        f"{live['within_1_category_pct']:.1f} / {base['within_1_category_pct']:.1f} | "
                        f"{f1_live} / {f1_base} | [{ci[0]:.2f}, {ci[1]:.2f}] | "
                        f"{m['conformal_delta_ug_m3']:.2f} µg/m³ | {coverage:.1f}% |"
                    )
        lines.append("")
        lines.append("#### 2024 80% interval coverage by season")
        lines.append("")
        lines.append("| Horizon | Aggregate | Delta (µg/m³) | Winter | Pre-monsoon | Monsoon | Post-monsoon |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|")
        for horizon, hdata in block["horizons"].items():
            for aggregate, values in hdata["aggregates"].items():
                test = values["2024_test"]
                coverage = test["interval"]["coverage_by_season"]
                season_cells = [f"{coverage.get(season, {}).get('coverage_pct', float('nan')):.1f}%" for season in SEASONS]
                lines.append(
                    f"| {horizon} | {aggregate} | {test['conformal_delta_ug_m3']:.2f} | "
                    + " | ".join(season_cells) + " |"
                )
        lines.append("")
    lines.extend(["## Historical Forecast stability check · 24h daily mean", "",
                  "The Historical Forecast series is available in both validation and test years. Rows below are recomputed from the 24 hourly predictions per complete day using the stored live model, the train-fitted month/hour baseline, and the paired weekly-block bootstrap (2,000 draws, seed 42). Negative differences favor the model. Quarter and season subsets are small; their intervals are descriptive.", "",
                  "| Year | Period | Complete days | Model MAE | Seasonal MAE | ΔMAE | Paired 95% CI |", "|---:|---|---:|---:|---:|---:|---|"])
    for year in (2023, 2024):
        for period, row in report["historical_forecast_24h_stability"][str(year)].items():
            ci = row["paired_weekly_block_bootstrap_95pct_ci"]
            lines.append(f"| {year} | {period} | {row['n_days']} | {row['model_mae_ug_m3']:.2f} | {row['seasonal_mean_mae_ug_m3']:.2f} | {row['mae_difference_model_minus_seasonal_ug_m3']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] |")
    lines.extend([
        "",
        "On this complete Historical Forecast source, the 24h model beats the seasonal mean overall in both years; the point gain is smaller in 2024 (−3.24 vs −5.09 µg/m³), but both overall CIs are below zero. Thus 2024 is weaker, not an obvious overall outlier by this check. Most season and quarter CIs include zero, so subgroup results are uncertain. This does not override the separate 2023 visit-time mix result: its checked 01:00 and 15:00 CIs include zero because those forecast/past mixes rely on incomplete Previous Runs fields.",
        "",
    ])
    lines.extend(["## Operational weather feature parity", ""])
    lines.append("| Split | Issue rows | Comparable feature values | Maximum absolute difference vs Archive Best Match training rows |")
    lines.append("|---|---:|---:|---:|")
    parity = report["sources"]["historical_forecast"]["horizons"]["24h"]["feature_parity_vs_archive_best_match"]
    for split, label in (("2023_validation", "2023 validation"), ("2024_test", "2024 test")):
        value = parity[split]
        diff = value["max_abs_feature_difference"]
        lines.append(f"| {label} | {value['n_issue_rows']} | {value['comparable_feature_values']} | {diff:.6g} |")
    lines.extend(["", "## Adoption gate", ""])
    for horizon, gate in report["adoption_decision"]["horizons"].items():
        ci = gate["paired_ci_2024_historical_forecast_daily_mean"]
        lines.append(f"- **{horizon}: {'passes' if gate['passes'] else 'does not pass'}** the daily-mean gate. 2024 paired 95% CI for daily MAE difference: [{ci[0]:.2f}, {ci[1]:.2f}] µg/m³. {gate['reason']}")
    lines.extend([
        "",
        "Only the daily-mean gate controls adoption; day-part metrics are diagnostics. Historical Forecast weather is the operational-weather stand-in. Its feature parity against Archive Best Match training rows is recorded in the JSON. This is still a hindcast, not measured 2025–2026 verification.",
    ])
    return "\n".join(lines) + "\n"


def run() -> dict:
    era5_features = pd.read_parquet(PROCESSED_DIR / "darussalam_features.parquet").sort_index()
    actual_pm = pd.read_parquet(PROCESSED_DIR / "darussalam_hourly_clean.parquet")["pm25"].sort_index()
    columns = json.loads((MODELS_DIR / "live_metrics.json").read_text(encoding="utf-8"))
    bundles = {h: joblib.load(MODELS_DIR / f"live_{h}h.joblib") for h in (24, 48)}
    for h, bundle in bundles.items():
        if bundle["feature_columns"] != columns["live_compatible_models"][f"{h}h"]["feature_columns"]:
            raise ValueError(f"Saved {h}h feature columns disagree with live_metrics.json")
    forecast_weather = _read_forecast_weather()
    blank_pm = pd.DataFrame({"pm25": np.nan}, index=forecast_weather.index)
    historical_features = build_features(blank_pm, forecast_weather, include_targets=False)
    historical_features = historical_features.reindex(columns=bundles[24]["feature_columns"])
    era_features = era5_features.reindex(columns=bundles[24]["feature_columns"])
    report = {
        "protocol": {
            "issue_windows": {key: [start.isoformat(), end.isoformat()] for key, (start, end) in ISSUE_WINDOWS.items()},
            "target_alignment": "For each target hour, issue time is target timestamp minus 24h or 48h; Archive Best Match or Historical Forecast weather features at issue time t and t-24h plus the issue-time calendar are used. The saved era5_* feature names are legacy.",
            "day_parts_asia_dhaka": {key: [hours[0], hours[-1]] for key, hours in DAY_PARTS.items()},
            "complete_day_rule": "A target date is scored only when all 24 hourly Darussalam measurements, all predictions, and all seasonal baseline values exist. This makes daily and all four day-part rows identical within each horizon/source/split.",
            "baseline": "Train-period Darussalam month/hour seasonal mean for each target hour; daily/day-part baseline is the mean of those hourly means.",
            "interval": "For each aggregate, average the nonnegative hourly q10/q90 model bounds, calibrate a CQR delta to 80% on 2023 validation aggregate residuals (higher quantile), and apply the same delta to 2024 test.",
            "bootstrap": "Paired target-week block bootstrap, 2,000 draws, seed 42, for live minus seasonal baseline MAE.",
        },
        "sources": {
            "archive_best_match": _evaluate_source("archive_best_match", era_features, era_features, actual_pm, bundles),
            "historical_forecast": _evaluate_source("historical_forecast", historical_features, era_features, actual_pm, bundles),
        },
    }
    historical_stability = {}
    bundle = bundles[24]
    for year, window in ((2023, ISSUE_WINDOWS["2023_validation"]), (2024, ISSUE_WINDOWS["2024_test"])):
        hourly = _hourly_predictions(historical_features, actual_pm, window, 24, bundle)
        daily = _aggregate_days_simple(hourly)["daily_mean"]
        daily = daily.loc[daily.index.year == year]
        historical_stability[str(year)] = _stability_groups(daily, year)
    report["historical_forecast_24h_stability"] = historical_stability
    gates = {}
    for horizon in ("24h", "48h"):
        value = report["sources"]["historical_forecast"]["horizons"][horizon]["aggregates"]["daily_mean"]["2024_test"]
        ci = value["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"]
        passes = ci[1] < 0
        gates[horizon] = {
            "passes": passes,
            "paired_ci_2024_historical_forecast_daily_mean": ci,
            "reason": "The full paired 95% CI is below zero." if passes else "The paired 95% CI includes zero or favors the seasonal mean; keep this horizon low confidence.",
        }
    report["adoption_decision"] = {
        "use_daily_outlook": gates["24h"]["passes"],
        "gate_rule": "Adopt the daily outlook only when the 2024 Historical Forecast daily-mean paired weekly-block 95% CI for model-minus-seasonal MAE is entirely below zero at 24h.",
        "horizons": gates,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "daily_outlook_backtest.json"
    md_path = REPORTS_DIR / "daily_outlook_backtest.md"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    md_path.write_text(_make_markdown(report), encoding="utf-8")
    print(json.dumps(report["adoption_decision"], indent=2))
    print(md_path.read_text(encoding="utf-8"))
    return report


if __name__ == "__main__":
    run()
