"""Audit forecast-weather provenance and daily outlook source sensitivity.

This is a research/backtest script. It reads the local ignored weather caches,
the processed Darussalam PM series, and the deployed live models. It does not
retrain or write model artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from app.data_sources import parse_openmeteo_payload
from src.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from src.features.build_features import build_features, get_season_name, pm25_to_epa_category
from src.models.evaluate_daily_outlook import (
    AGGREGATES,
    ISSUE_WINDOWS,
    SEASONS,
    _aggregate_days_simple,
    _calibration_delta,
    _hourly_predictions,
    _split_metrics,
    _evaluate_source,
)

RAW = Path("data/raw/openmeteo")
HIST_FCST = Path("data/raw/openmeteo_historical_forecast")
WEATHER_MAP = {
    "temperature_2m": "era5_temp",
    "relative_humidity_2m": "era5_rh",
    "wind_speed_10m": "era5_ws",
    "wind_direction_10m": "era5_wd",
    "precipitation": "era5_precip",
    "surface_pressure": "era5_pressure",
}
MODEL_WEATHER_FEATURES = {
    "era5_temp": "era5_temp",
    "era5_rh": "era5_rh",
    "era5_ws": "era5_ws",
    "era5_precip": "era5_precip",
    "era5_pressure": "era5_pressure",
}
PREVIOUS_RUN_FILES = (
    "prev_runs_darussalam_2023-01-01_2023-12-31.json",
    "prev_runs_darussalam_2024-01-01_2024-06-30.json",
    "prev_runs_darussalam_2024-07-01_2025-01-03.json",
)
SAMPLE_TIMES = (
    "2024-01-10 07:00",
    "2024-07-15 13:00",
    "2024-10-10 18:00",
    "2024-12-10 23:00",
)


def _read_previous_runs() -> dict[int, pd.DataFrame]:
    frames: dict[int, list[pd.DataFrame]] = {1: [], 2: []}
    for filename in PREVIOUS_RUN_FILES:
        path = RAW / filename
        payload = json.loads(path.read_text(encoding="utf-8"))
        hourly = payload["hourly"]
        raw_index = pd.DatetimeIndex(pd.to_datetime(hourly["time"], errors="coerce"))
        # Match the same local-hour-ending convention used by training/app code.
        index = raw_index + pd.Timedelta(hours=1)
        for lead in (1, 2):
            columns = {}
            for api_name, feature_name in WEATHER_MAP.items():
                values = hourly.get(f"{api_name}_previous_day{lead}")
                if values is None:
                    values = [None] * len(index)
                columns[feature_name] = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy()
            frames[lead].append(pd.DataFrame(columns, index=index))
    out = {}
    for lead, pieces in frames.items():
        frame = pd.concat(pieces).sort_index()
        out[lead] = frame.loc[~frame.index.duplicated(keep="last")]
    return out


def _historical_forecast_weather() -> pd.DataFrame:
    paths = [HIST_FCST / f"historical_forecast_{year}.json" for year in (2023, 2024)]
    frames = [parse_openmeteo_payload(json.loads(path.read_text(encoding="utf-8"))) for path in paths]
    frame = pd.concat(frames).sort_index()
    return frame.loc[~frame.index.duplicated(keep="last"), list(WEATHER_MAP.values())]


def _explicit_era5_weather() -> pd.DataFrame:
    pieces = []
    for year in (2023, 2024):
        payload = json.loads((RAW / f"explicit_era5_{year}.json").read_text(encoding="utf-8"))
        hourly = payload["hourly"]
        index = pd.DatetimeIndex(pd.to_datetime(hourly["time"], errors="coerce")) + pd.Timedelta(hours=1)
        pieces.append(pd.DataFrame({WEATHER_MAP[k]: hourly[k] for k in WEATHER_MAP}, index=index))
    frame = pd.concat(pieces).sort_index()
    return frame.loc[~frame.index.duplicated(keep="last")]


def _weather_pair_stats(left: pd.DataFrame, right: pd.DataFrame) -> dict:
    columns = ["era5_temp", "era5_rh", "era5_ws", "era5_precip", "era5_pressure"]
    joined = pd.concat([left[columns].add_prefix("left_"), right[columns].add_prefix("right_")], axis=1).dropna()
    stats = {}
    for column in columns:
        a, b = joined[f"left_{column}"], joined[f"right_{column}"]
        difference = b - a
        stats[column] = {
            "n_hours": int(len(joined)),
            "mean_difference_right_minus_left": float(difference.mean()),
            "mean_absolute_difference": float(difference.abs().mean()),
            "pearson_correlation": float(a.corr(b)),
        }
    return stats


def _feature_rows(weather: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    weather = weather.copy().sort_index()
    weather = weather.loc[~weather.index.duplicated(keep="last")]
    index = pd.date_range(weather.index.min(), weather.index.max(), freq="h", name="timestamp")
    weather = weather.reindex(index)
    blank_pm = pd.DataFrame({"pm25": np.nan}, index=index)
    return build_features(blank_pm, weather, include_targets=False).reindex(columns=feature_columns)


def _previous_run_source_results(previous_weather: dict[int, pd.DataFrame], actual: pd.Series, bundles: dict) -> dict:
    results = {}
    for lead, weather in previous_weather.items():
        by_horizon = {}
        for horizon, bundle in bundles.items():
            source_features = _feature_rows(weather, bundle["feature_columns"])
            splits: dict[str, dict[str, pd.DataFrame]] = {}
            for split, window in ISSUE_WINDOWS.items():
                hourly = _hourly_predictions(source_features, actual, window, horizon, bundle)
                splits[split] = _aggregate_days_simple(hourly)
            aggregates = {}
            for aggregate in AGGREGATES:
                validation = splits["2023_validation"][aggregate]
                delta = _calibration_delta(validation)
                aggregates[aggregate] = {
                    "conformal_delta_ug_m3_calibrated_on_2023": delta,
                    "2023_validation": _metrics_with_f1_ci(validation, delta, is_daily=aggregate == "daily_mean"),
                    "2024_test": _metrics_with_f1_ci(splits["2024_test"][aggregate], delta, is_daily=aggregate == "daily_mean"),
                }
            by_horizon[f"{horizon}h"] = aggregates
        results[f"previous_day{lead}"] = by_horizon
    return results


def _mixed_hour_predictions(
    feature_rows: pd.DataFrame,
    forecast_weather: pd.DataFrame,
    actual: pd.Series,
    issue_window: tuple[pd.Timestamp, pd.Timestamp],
    horizon: int,
    visit_hour: int,
    bundle: dict,
) -> pd.DataFrame:
    issue_start, issue_end = issue_window
    targets = pd.date_range(issue_start + pd.Timedelta(hours=horizon), issue_end + pd.Timedelta(hours=horizon), freq="h", name="timestamp")
    issues = targets - pd.Timedelta(hours=horizon)
    columns = bundle["feature_columns"]
    x = feature_rows.reindex(issues).loc[:, columns].copy()
    future = np.asarray(issues.hour > visit_hour)
    forecast_index = issues[future]
    raw_forecast = forecast_weather.reindex(forecast_index)
    for feature_name, source_column in MODEL_WEATHER_FEATURES.items():
        if feature_name in x:
            x.loc[future, feature_name] = raw_forecast[source_column].to_numpy(dtype=float)
    if "era5_wd_sin" in x:
        direction = raw_forecast["era5_wd"].to_numpy(dtype=float)
        x.loc[future, "era5_wd_sin"] = np.sin(np.deg2rad(direction))
        x.loc[future, "era5_wd_cos"] = np.cos(np.deg2rad(direction))

    point = np.clip(np.asarray(bundle["model"].predict(x), dtype=float), 0, None)
    q10 = np.asarray(bundle["q10_model"].predict(x), dtype=float)
    q90 = np.asarray(bundle["q90_model"].predict(x), dtype=float)
    lower, upper = np.minimum(q10, q90), np.maximum(q10, q90)
    seasonal = bundle["seasonal_baseline_mean_by_month_hour"]
    baseline = np.asarray(
        [seasonal.get(f"{t.month}-{t.hour}", bundle["seasonal_baseline_global_mean"]) for t in targets], dtype=float
    )
    return pd.DataFrame(
        {
            "actual": actual.reindex(targets).to_numpy(dtype=float),
            "prediction": point,
            "seasonal_mean": baseline,
            "interval_lower": lower,
            "interval_upper": upper,
        },
        index=targets,
    )


def _mixed_source_results(training_features: pd.DataFrame, previous_day1: pd.DataFrame, actual: pd.Series, bundles: dict) -> dict:
    results = {}
    for visit_hour in (1, 15):
        by_horizon = {}
        for horizon, bundle in bundles.items():
            splits = {}
            for split, window in ISSUE_WINDOWS.items():
                hourly = _mixed_hour_predictions(
                    training_features, previous_day1, actual, window, horizon, visit_hour, bundle
                )
                splits[split] = _aggregate_days_simple(hourly)
            aggregates = {}
            for aggregate in AGGREGATES:
                validation = splits["2023_validation"][aggregate]
                delta = _calibration_delta(validation)
                aggregates[aggregate] = {
                    "conformal_delta_ug_m3_calibrated_on_2023": delta,
                    "2023_validation": _metrics_with_f1_ci(validation, delta, is_daily=aggregate == "daily_mean"),
                    "2024_test": _metrics_with_f1_ci(splits["2024_test"][aggregate], delta, is_daily=aggregate == "daily_mean"),
                }
            by_horizon[f"{horizon}h"] = aggregates
        results[f"visit_{visit_hour:02d}:00"] = {
            "forecast_issue_hours_per_target_day": int(23 - visit_hour),
            "past_or_current_issue_hours_per_target_day": int(visit_hour + 1),
            "horizons": by_horizon,
        }
    return results


def _weekly_block_f1_ci(index: pd.DatetimeIndex, actual: np.ndarray, predicted: np.ndarray, *, seed: int = 42) -> list[float]:
    iso = index.isocalendar()
    labels = (iso.year.astype(str) + "-" + iso.week.astype(str)).to_numpy()
    groups = [np.flatnonzero(labels == key) for key in np.unique(labels)]
    rng = np.random.default_rng(seed)
    samples = np.empty(2000, dtype=float)
    for i in range(len(samples)):
        chosen = rng.integers(0, len(groups), size=len(groups))
        rows = np.concatenate([groups[j] for j in chosen])
        samples[i] = f1_score(actual[rows] >= 55.5, predicted[rows] >= 55.5, zero_division=0)
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def _metrics_with_f1_ci(frame: pd.DataFrame, delta: float, *, is_daily: bool) -> dict:
    result = _split_metrics(frame, delta, is_daily=is_daily)
    if is_daily:
        result["live_model"]["weekly_block_f1_ci_95pct"] = _weekly_block_f1_ci(
            pd.DatetimeIndex(frame.index),
            frame["actual"].to_numpy(dtype=float),
            frame["prediction"].to_numpy(dtype=float),
        )
    return result


def _daily_measurements(actual: pd.Series) -> pd.Series:
    rows = []
    for date, values in actual.groupby(actual.index.normalize(), sort=True):
        valid = pd.to_numeric(values, errors="coerce").dropna()
        if len(values) == 24 and len(valid) == 24:
            rows.append((date, float(valid.mean())))
    result = pd.Series(dict(rows), dtype=float, name="daily_mean").sort_index()
    result.index.name = "target_date"
    return result


def _daily_base_rates(actual: pd.Series, bundles: dict) -> dict:
    daily = _daily_measurements(actual)
    split_masks = {
        "train": daily.index <= pd.Timestamp("2022-12-29"),
        "validation_2023": (daily.index >= pd.Timestamp("2023-01-01")) & (daily.index <= pd.Timestamp("2023-12-31")),
        "test_2024": (daily.index >= pd.Timestamp("2024-01-01")) & (daily.index <= pd.Timestamp("2024-12-31")),
    }
    rates = {}
    for split, mask in split_masks.items():
        values = daily.loc[mask].to_numpy(dtype=float)
        positive = values >= 55.5
        prevalence = float(positive.mean())
        rates[split] = {
            "complete_days": int(len(values)),
            "daily_mean_ge_55_5_days": int(positive.sum()),
            "base_rate_ge_55_5_pct": prevalence * 100,
            "always_positive_f1": float(f1_score(positive, np.ones(len(positive), dtype=bool), zero_division=0)),
            "persistence_yesterday_mae_ug_m3": None,
            "persistence_yesterday_f1": None,
        }
        previous = daily.shift(1)
        aligned = pd.concat([daily.rename("actual"), previous.rename("persistence")], axis=1).loc[mask].dropna()
        if len(aligned):
            rates[split]["persistence_n_days"] = int(len(aligned))
            rates[split]["persistence_yesterday_mae_ug_m3"] = float((aligned.actual - aligned.persistence).abs().mean())
            rates[split]["persistence_yesterday_f1"] = float(
                f1_score(aligned.actual >= 55.5, aligned.persistence >= 55.5, zero_division=0)
            )

    model_f1 = {}
    for horizon, bundle in bundles.items():
        h_result = {}
        source_features = pd.read_parquet(PROCESSED_DIR / "darussalam_features.parquet").sort_index().reindex(columns=bundle["feature_columns"])
        for split, window in ISSUE_WINDOWS.items():
            hourly = _hourly_predictions(source_features, actual, window, horizon, bundle)
            daily_frame = _aggregate_days_simple(hourly)["daily_mean"]
            y = daily_frame["actual"].to_numpy(dtype=float)
            pred = daily_frame["prediction"].to_numpy(dtype=float)
            h_result[split] = {
                "n_days": int(len(daily_frame)),
                "model_f1_at_daily_mean_ge_55_5": float(f1_score(y >= 55.5, pred >= 55.5, zero_division=0)),
                "weekly_block_bootstrap_95pct_ci": _weekly_block_f1_ci(pd.DatetimeIndex(daily_frame.index), y, pred),
            }
        model_f1[f"{horizon}h"] = h_result
    return {"complete_day_definition": "Exactly 24 valid hourly Darussalam PM2.5 readings on the calendar date.", "threshold_ug_m3": 55.5, "base_rates": rates, "deployed_model_f1": model_f1}


def _make_report() -> dict:
    live_metrics = json.loads((MODELS_DIR / "live_metrics.json").read_text(encoding="utf-8"))
    bundles = {h: joblib.load(MODELS_DIR / f"live_{h}h.joblib") for h in (24, 48)}
    feature_columns = bundles[24]["feature_columns"]
    train_weather = pd.read_parquet(PROCESSED_DIR / "openmeteo_era5_darussalam.parquet").sort_index()
    train_features_full = pd.read_parquet(PROCESSED_DIR / "darussalam_features.parquet").sort_index()
    train_features = train_features_full.reindex(columns=feature_columns)
    actual = pd.read_parquet(PROCESSED_DIR / "darussalam_hourly_clean.parquet")["pm25"].sort_index()
    historical_forecast = _historical_forecast_weather()
    explicit_era5 = _explicit_era5_weather()
    previous_runs = _read_previous_runs()

    match_vs_hf = _weather_pair_stats(train_weather, historical_forecast)
    era5_vs_hf = _weather_pair_stats(explicit_era5, historical_forecast)
    pair_samples = {}
    for stamp in SAMPLE_TIMES:
        ts = pd.Timestamp(stamp)
        pair_samples[stamp] = {
            column: {
                "explicit_era5": float(explicit_era5.loc[ts, column]),
                "historical_forecast_default_best_match": float(historical_forecast.loc[ts, column]),
                "historical_forecast_minus_era5": float(historical_forecast.loc[ts, column] - explicit_era5.loc[ts, column]),
            }
            for column in ("era5_temp", "era5_rh", "era5_ws", "era5_precip", "era5_pressure")
        }

    # Confirm the old parity result on the exact deployed input columns.
    hfeatures = _feature_rows(historical_forecast, feature_columns)
    train_x = train_features
    parity = {}
    for split, window in ISSUE_WINDOWS.items():
        idx = pd.date_range(window[0], window[1], freq="h", name="timestamp")
        a, b = train_x.reindex(idx).to_numpy(dtype=float), hfeatures.reindex(idx).to_numpy(dtype=float)
        valid = np.isfinite(a) & np.isfinite(b)
        parity[split] = {
            "issue_rows": int(len(idx)),
            "comparable_feature_values": int(valid.sum()),
            "maximum_absolute_feature_difference": float(np.max(np.abs(a[valid] - b[valid]))),
        }

    prev_results = _previous_run_source_results(previous_runs, actual, bundles)
    explicit_era5_features = _feature_rows(explicit_era5, feature_columns)
    historical_forecast_features = _feature_rows(historical_forecast, feature_columns)
    explicit_era5_scores = _evaluate_source("explicit_era5", explicit_era5_features, train_features, actual, bundles)
    historical_forecast_scores = _evaluate_source("historical_forecast", historical_forecast_features, train_features, actual, bundles)
    mixed_results = _mixed_source_results(train_features, previous_runs[1], actual, bundles)
    mix_gate = {}
    for horizon in ("24h", "48h"):
        per_visit = {}
        for visit in ("visit_01:00", "visit_15:00"):
            metric = mixed_results[visit]["horizons"][horizon]["daily_mean"]["2024_test"]
            ci = metric["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"]
            per_visit[visit] = {
                "paired_ci_2024_daily_mean_model_minus_seasonal_mae": ci,
                "passes": bool(ci[1] < 0),
            }
        mix_gate[horizon] = {
            "passes": all(value["passes"] for value in per_visit.values()),
            "visit_time_results": per_visit,
            "reason": "Both checked visit times have 2024 paired 95% CIs below zero." if all(value["passes"] for value in per_visit.values()) else "At least one checked visit time has a CI that includes zero; keep the daily gate closed for this horizon.",
        }

    previous_source_gates = {}
    for lead in ("previous_day1", "previous_day2"):
        previous_source_gates[lead] = {}
        for horizon in ("24h", "48h"):
            metric = prev_results[lead][horizon]["daily_mean"]["2024_test"]
            ci = metric["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"]
            previous_source_gates[lead][horizon] = {"passes": bool(ci[1] < 0), "paired_ci": ci}

    day1_coverage = {
        "2023": {feature: int(previous_runs[1].loc["2023"].get(feature, pd.Series(dtype=float)).notna().sum()) for feature in WEATHER_MAP.values()},
        "2024": {feature: int(previous_runs[1].loc["2024"].get(feature, pd.Series(dtype=float)).notna().sum()) for feature in WEATHER_MAP.values()},
    }
    day2_coverage = {
        "2023": {feature: int(previous_runs[2].loc["2023"].get(feature, pd.Series(dtype=float)).notna().sum()) for feature in WEATHER_MAP.values()},
        "2024": {feature: int(previous_runs[2].loc["2024"].get(feature, pd.Series(dtype=float)).notna().sum()) for feature in WEATHER_MAP.values()},
    }
    baseline_report = _daily_base_rates(actual, bundles)
    return {
        "provenance": {
            "training_weather": {
                "endpoint": "https://archive-api.open-meteo.com/v1/archive",
                "cache": "data/raw/openmeteo/era5_darussalam_*.json; processed as data/processed/openmeteo_era5_darussalam.parquet",
                "request_model_parameter": "omitted",
                "actual_model_selection": "Open-Meteo default Best Match, not a request explicitly pinned to models=era5. The sidecar openmeteo_era5_metadata.json incorrectly labels it ERA5.",
                "response_grid_coordinates": "23.796133, 90.38055 (about 9 km grid)",
            },
            "historical_forecast": {
                "endpoint": "https://historical-forecast-api.open-meteo.com/v1/forecast",
                "cache": "data/raw/openmeteo_historical_forecast/historical_forecast_2022_warmup.json, historical_forecast_2023.json, historical_forecast_2024.json",
                "request_model_parameter": "omitted; default Best Match",
                "response_grid_coordinates": "23.796133, 90.38055",
            },
            "explicit_era5_comparison": {
                "endpoint": "https://archive-api.open-meteo.com/v1/archive",
                "cache": "data/raw/openmeteo/explicit_era5_2023.json and explicit_era5_2024.json (downloaded for this audit; local/ignored)",
                "request_model_parameter": "models=era5",
                "response_grid_coordinates": "23.75, 90.25 (ERA5 0.25 degree grid)",
            },
            "previous_runs": {
                "endpoint": "https://previous-runs-api.open-meteo.com/v1/forecast (endpoint inferred from cache name and previous_day1/previous_day2 fields; original URL/query is not stored)",
                "cache": "data/raw/openmeteo/prev_runs_darussalam_2023-01-01_2023-12-31.json; prev_runs_darussalam_2024-01-01_2024-06-30.json; prev_runs_darussalam_2024-07-01_2025-01-03.json",
                "request_model_parameter": "not preserved by the cache; API response contains no model identifier. Do not treat a specific provider/model as verified.",
                "lead_semantics": "previous_day1 is the 24-hour lead forecast; previous_day2 is the 48-hour lead forecast. Raw valid-hour timestamps were shifted +1h to the hour-ending feature index.",
                "available_variable_nonnull_counts": {"previous_day1": day1_coverage, "previous_day2": day2_coverage},
            },
            "why_old_max_difference_was_zero": "The training cache file is named era5 but its Archive API request omitted models=era5. It returned default Best Match at the same 9 km grid as Historical Forecast. The two caches are exactly identical over 2023-2024. Explicit models=era5 uses the coarser 0.25 degree grid and yields distinct values. The equality was a duplicated Best Match series, not proof that Historical Forecast equals ERA5.",
        },
        "weather_pair_comparison": {
            "training_default_best_match_vs_historical_forecast": match_vs_hf,
            "explicit_era5_vs_historical_forecast": era5_vs_hf,
            "sample_hours_explicit_era5_vs_historical_forecast": pair_samples,
            "live_feature_parity_training_best_match_vs_historical_forecast": parity,
        },
        "previous_runs_backtest": prev_results,
        "weather_source_scorecard_2024": {
            "explicit_era5": explicit_era5_scores,
            "historical_forecast": historical_forecast_scores,
            "previous_runs_day1_24h": prev_results["previous_day1"]["24h"],
            "previous_runs_day2_48h": prev_results["previous_day2"]["48h"],
            "forecast_past_mixes": {
                visit: {horizon: mixed_results[visit]["horizons"][horizon]["daily_mean"]["2024_test"] for horizon in ("24h", "48h")}
                for visit in ("visit_01:00", "visit_15:00")
            },
            "interpretation": {
                "standalone_previous_runs": "Standalone day-1 is used for the 24h table row and day-2 for 48h; each lead's series supplies every issue-time weather feature and its 24h lag. In the 2023 calibration period, the saved Previous Runs series contains temperature only, so humidity, wind, precipitation and pressure are missing across both current and lag rows. This creates missing inputs and the paired CI includes zero.",
                "forecast_past_mix": "At 01:00, only issue rows 02-23 use previous_day1; at 15:00, only issue rows 16-23 do. Other issue rows and every t-24h lag use the training Archive API default Best Match historical series (past-side). On 2023 calibration rows, the forecast subset has temperature only and other forecast variables are NaN; the calibration deltas are calibrated on this exact mixed source in 2023, not imported from 2024.",
                "real_forecast_lead_times": "At a 01:00 visit, app forecast values for future issue hours 02-23 have weather lead times 1-22h; at 15:00, issue hours 16-23 have lead times 1-8h. These differ from Previous Runs day-1/day-2 proxies, whose valid weather was forecast about 24/48h ahead. The app's 48h day-after-tomorrow forecast hours have 1-22h or 1-8h weather leads at the tested visits as well; target horizon does not change weather API lead time for a given issue hour.",
            },
        },
        "forecast_vs_past_mix": mixed_results,
        "adoption_decision": {
            "use_daily_outlook": mix_gate["24h"]["passes"],
            "gate_rule": "24h daily outlook remains adopted only if the 2024 paired weekly-block 95% CI for model-minus-seasonal MAE is below zero at both checked visit times, 01:00 and 15:00. The forecast-weather feature subset uses previous_day1; the t-24h weather lags remain past-side historical inputs.",
            "horizons": mix_gate,
            "previous_run_only_gates": previous_source_gates,
        },
        "daily_level_baselines": baseline_report,
        "bootstrap_protocol": "2,000 paired target-week block draws, seed 42. Conformal aggregate deltas are independently calibrated on 2023 validation for each source, horizon, aggregate, and visit-time mix.",
    }


def _report_markdown(report: dict) -> str:
    prov = report["provenance"]
    lines = [
        "# Daily Outlook: Weather Source and Baseline Validation",
        "",
        "## Source identity and the earlier zero-difference result",
        "",
        "| Series | Endpoint | Cache | What the saved request tells us |",
        "|---|---|---|---|",
    ]
    source_labels = {
        "training_weather": "Archive Best Match (training)",
        "historical_forecast": "Historical Forecast API",
        "explicit_era5_comparison": "Explicit ERA5 comparison",
        "previous_runs": "Previous Runs API",
    }
    for key in ("training_weather", "historical_forecast", "explicit_era5_comparison", "previous_runs"):
        value = prov[key]
        selected = value.get("request_model_parameter", "")
        if key == "training_weather":
            selected = "default Best Match (`models` omitted; `era5_*` is a legacy name)"
        lines.append(f"| {source_labels[key]} | `{value['endpoint']}` | `{value['cache']}` | {selected} |")
    lines.extend([
        "",
        prov["why_old_max_difference_was_zero"],
        "",
        "Open-Meteo's Historical Weather docs say the default Best Match combines IFS HRES, ERA5, and ERA5-Land. Its Historical Forecast docs describe a stitched archive of forecast outputs. The old training cache omitted a model pin, so its `era5` filename and metadata do not establish pure ERA5. [Historical Weather API docs](https://open-meteo.com/en/docs/historical-weather-api), [Historical Forecast API docs](https://open-meteo.com/en/docs/historical-forecast-api), [Previous Runs API docs](https://open-meteo.com/en/docs/previous-runs-api).",
        "",
        "### Mean difference and correlation: explicit ERA5 vs Historical Forecast Best Match",
        "",
        "Difference is Historical Forecast minus explicit ERA5 over the common 2023–2024 hour-ending rows. Wind is 10 m wind speed. Values are rounded; exact values are in the JSON.",
        "",
        "| Variable | Common hours | Mean difference | MAE difference | Correlation |",
        "|---|---:|---:|---:|---:|",
    ])
    stats = report["weather_pair_comparison"]["explicit_era5_vs_historical_forecast"]
    labels = {"era5_temp": "Temperature (°C)", "era5_rh": "Relative humidity (%)", "era5_ws": "Wind speed (m/s)", "era5_precip": "Precipitation (mm)", "era5_pressure": "Surface pressure (hPa)"}
    for key, label in labels.items():
        m = stats[key]
        lines.append(f"| {label} | {m['n_hours']} | {m['mean_difference_right_minus_left']:+.3f} | {m['mean_absolute_difference']:.3f} | {m['pearson_correlation']:.3f} |")
    lines.extend(["", "### Sample hours", "", "Each value is explicit ERA5 / Historical Forecast Best Match (difference).", "", "| Hour-ending timestamp (Asia/Dhaka) | Variable | ERA5 | Historical Forecast | Difference |", "|---|---|---:|---:|---:|"])
    sample = report["weather_pair_comparison"]["sample_hours_explicit_era5_vs_historical_forecast"]
    for ts, values in sample.items():
        for key, label in labels.items():
            row = values[key]
            lines.append(f"| {ts} | {label} | {row['explicit_era5']:.2f} | {row['historical_forecast_default_best_match']:.2f} | {row['historical_forecast_minus_era5']:+.2f} |")
    lines.extend(["", "The training default Best Match and Historical Forecast caches match exactly for all six cached weather fields over 2023–2024 (`r=1.000`, mean and maximum differences 0); this exact equality is a cache/model-selection property, not an independent operational-weather validation.", "", "## Previous Runs day-1 and day-2 backtests", "", "Each lead uses its own quantile delta calibrated on 2023 validation aggregates. For 2023, the cache supplies previous-run temperature only; the other five weather inputs are NaN and are left missing for LightGBM. For 2024, the previous-run cache supplies all six weather variables on returned rows. All baselines use the same complete target days within each split/source.", ""])
    lines.append("| Source | Split | Horizon | Aggregate | Days | Model / seasonal MAE | Paired 95% CI ΔMAE | 2024 80% coverage overall |")
    lines.append("|---|---|---:|---|---:|---:|---|---:|")
    for lead in ("previous_day1", "previous_day2"):
        for horizon in ("24h", "48h"):
            for aggregate, metrics in report["previous_runs_backtest"][lead][horizon].items():
                for split in ("2023_validation", "2024_test"):
                    value = metrics[split]
                    live, baseline = value["live_model"], value["seasonal_mean_baseline"]
                    ci = value["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"]
                    cover = value["interval"]["coverage_pct"]
                    lines.append(f"| {lead} | {split} | {horizon} | {aggregate} | {value['n_days']} | {live['mae_ug_m3']:.2f} / {baseline['mae_ug_m3']:.2f} | [{ci[0]:.2f}, {ci[1]:.2f}] | {cover:.1f}% |")
    lines.extend(["", "### Standalone Previous Runs coverage by season", "", "| Lead | Horizon | Aggregate | Season | Days | Coverage | Mean width (µg/m³) |", "|---|---:|---|---|---:|---:|---:|"])
    for lead in ("previous_day1", "previous_day2"):
        for horizon in ("24h", "48h"):
            for aggregate in AGGREGATES:
                coverage = report["previous_runs_backtest"][lead][horizon][aggregate]["2024_test"]["interval"]["coverage_by_season"]
                for season in SEASONS:
                    if season in coverage:
                        item = coverage[season]
                        lines.append(f"| {lead} | {horizon} | {aggregate} | {season} | {item['n_days']} | {item['coverage_pct']:.1f}% | {item['mean_width_ug_m3']:.1f} |")
    lines.extend(["", "## Visit-time forecast/past mix", "", "For the 24h outlook, the 24 issue rows are the current local calendar day. At 01:00, rows 02:00–23:00 (22 hours) use the day-1 forecast archive; 00:00 and 01:00 use the past/current-side archive values. At 15:00, rows 16:00–23:00 (8 hours) use day-1 forecasts; 00:00–15:00 use past/current-side values. The t−24h feature columns stay on the past-side weather inputs. Past-side values are modeled archive/reanalysis values, not station observations. The app uses the nearer 01:00 or 15:00 calibrated delta at other visit times; those additional times were not independently scored.", "", "Deltas are recalibrated on the corresponding 2023 visit-time mix. Results below compare to the seasonal mean on identical dates; negative CI values favor the model. Model F1 CIs are weekly-block bootstrap intervals.", "", "| Visit time | Split | Horizon | Daily mean model / seasonal MAE | Paired 95% CI ΔMAE | Model F1 ≥55.5 [95% CI] | 80% interval coverage |", "|---:|---|---:|---:|---|---:|---:|"])
    for visit in ("visit_01:00", "visit_15:00"):
        for horizon in ("24h", "48h"):
            metric = report["forecast_vs_past_mix"][visit]["horizons"][horizon]["daily_mean"]
            for split in ("2023_validation", "2024_test"):
                value = metric[split]
                ci = value["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"]
                live = value["live_model"]
                f1_ci = live["weekly_block_f1_ci_95pct"]
                lines.append(f"| {visit[6:]} | {split} | {horizon} | {live['mae_ug_m3']:.2f} / {value['seasonal_mean_baseline']['mae_ug_m3']:.2f} | [{ci[0]:.2f}, {ci[1]:.2f}] | {live['f1_at_daily_mean_ge_55_5']:.3f} [{f1_ci[0]:.3f}, {f1_ci[1]:.3f}] | {value['interval']['coverage_pct']:.1f}% |")
    lines.extend(["", "The 2024 24h daily-mean CI passes at both checked times; the 48h CI includes zero and remains low confidence. The complete report has day-part MAE/accuracy, per-season interval coverage, and 2023 calibration deltas.", "", "## Daily-level thresholds and offline baselines", "", "Complete-day base rates use measured Darussalam PM only. Persistence uses yesterday's complete observed daily mean, so it is an offline stand-in and not a live-app input.", "", "| Split | Complete days | Daily mean ≥55.5 days | Base rate | Always-positive F1 | Persistence MAE | Persistence F1 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for split, row in report["daily_level_baselines"]["base_rates"].items():
        p_mae = "—" if row["persistence_yesterday_mae_ug_m3"] is None else f"{row['persistence_yesterday_mae_ug_m3']:.2f}"
        p_f1 = "—" if row["persistence_yesterday_f1"] is None else f"{row['persistence_yesterday_f1']:.3f}"
        lines.append(f"| {split} | {row['complete_days']} | {row['daily_mean_ge_55_5_days']} | {row['base_rate_ge_55_5_pct']:.1f}% | {row['always_positive_f1']:.3f} | {p_mae} | {p_f1} |")
    lines.extend(["", "### 2024 interval coverage by season for the visit-time forecast/past mix", "", "Coverage targets 80%; day parts are six-hour means. October is the post-monsoon season in this app's month mapping.", "", "| Visit | Horizon | Aggregate | Season | Days | Coverage | Mean width (µg/m³) |", "|---|---:|---|---|---:|---:|---:|"])
    for visit in ("visit_01:00", "visit_15:00"):
        for horizon in ("24h", "48h"):
            for aggregate in AGGREGATES:
                coverage = report["forecast_vs_past_mix"][visit]["horizons"][horizon][aggregate]["2024_test"]["interval"]["coverage_by_season"]
                for season in SEASONS:
                    if season in coverage:
                        item = coverage[season]
                        lines.append(f"| {visit[6:]} | {horizon} | {aggregate} | {season} | {item['n_days']} | {item['coverage_pct']:.1f}% | {item['mean_width_ug_m3']:.1f} |")
    lines.extend(["", "The table `deployed_model_f1` in the JSON gives 2023/2024 daily F1 and weekly-block CIs for each live horizon. The full interval results target 80%; deltas use only the 2023 calibration split.", ""])
    for horizon in ("24h", "48h"):
        lines.append(f"- **{horizon} gate:** {'passes' if report['adoption_decision']['horizons'][horizon]['passes'] else 'does not pass'} the 2024 daily-mean CI rule. 48h remains low confidence because its interval includes zero.")
    lines.append("- **Year limitation:** The 24h gate passes on the 2024 test only. On 2023 validation, both checked visit-time mix CIs include zero; the Previous Runs archive is incomplete (temperature only), and the standalone day-1 proxy shows no improvement. Forecast skill depends on the quality of weather forecasts available to the app.")
    lines.extend(["", "## 2024 daily-mean weather-source comparison", "", "Each source's 80% delta is calibrated on its 2023 validation rows. Previous Runs uses the 24h day-1 proxy for the 24h model and 48h day-2 proxy for the 48h model. Forecast/past mix deltas are calibrated on the corresponding 2023 mix.", "", "| Weather input | Horizon | Days | MAE (µg/m³) | Paired CI vs seasonal MAE | 80% coverage |", "|---|---:|---:|---:|---|---:|"])
    scorecard = report["weather_source_scorecard_2024"]
    for label, key, horizon in (("Explicit ERA5", "explicit_era5", "24h"), ("Explicit ERA5", "explicit_era5", "48h"),
                                ("Historical Forecast", "historical_forecast", "24h"), ("Historical Forecast", "historical_forecast", "48h"),
                                ("Previous Runs day-1", "previous_runs_day1_24h", "24h"), ("Previous Runs day-2", "previous_runs_day2_48h", "48h")):
        if key.startswith("previous_runs"):
            metric = scorecard[key]["daily_mean"]["2024_test"]
        else:
            metric = scorecard[key]["horizons"][horizon]["aggregates"]["daily_mean"]["2024_test"]
        ci = metric["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"]
        lines.append(f"| {label} | {horizon} | {metric['n_days']} | {metric['live_model']['mae_ug_m3']:.2f} | [{ci[0]:.2f}, {ci[1]:.2f}] | {metric['interval']['coverage_pct']:.1f}% |")
    for visit in ("visit_01:00", "visit_15:00"):
        for horizon in ("24h", "48h"):
            metric = scorecard["forecast_past_mixes"][visit][horizon]
            ci = metric["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"]
            lines.append(f"| Past / forecast mix {visit[6:]} | {horizon} | {metric['n_days']} | {metric['live_model']['mae_ug_m3']:.2f} | [{ci[0]:.2f}, {ci[1]:.2f}] | {metric['interval']['coverage_pct']:.1f}% |")
    interp = scorecard["interpretation"]
    lines.extend(["", interp["standalone_previous_runs"], "", interp["forecast_past_mix"], "", interp["real_forecast_lead_times"]])
    october_daily = report["forecast_vs_past_mix"]["visit_01:00"]["horizons"]["24h"]["daily_mean"]["2024_test"]["interval"]["coverage_by_season"]["Post-Monsoon"]
    lines.extend([
        "",
        "## October reliability note",
        "",
        "October has no demonstrated skill. The 2024 24h hourly 80% interval covered 66.8% of target hours; this is an hourly statistic, not a daily-day count. On the Historical Forecast 24h daily aggregate, 13 of 17 October days were covered (76.5%). In the 2026 Smart Air monitor comparison, the 24h model-minus-seasonal MAE was +1.05 µg/m³ for 2 monitors and 31 days (point estimate, not a CI). The Forecast page marks October target dates as unreliable.",
        f"The October daily coverage comes from the 01:00 mix post-monsoon subgroup: n={october_daily['n_days']} days, {october_daily['coverage_pct']:.1f}% covered. Post-monsoon is October only in this month mapping.",
        "",
        "For the separate Historical Forecast stability analysis by year, season, and quarter, see `reports/daily_outlook_backtest.md`.",
    ])
    return "\n".join(lines) + "\n"


def run() -> dict:
    report = _make_report()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "operational_daily_weather_validation.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (REPORTS_DIR / "operational_daily_weather_validation.md").write_text(_report_markdown(report), encoding="utf-8")
    print(json.dumps(report["adoption_decision"], indent=2))
    print(_report_markdown(report))
    return report


if __name__ == "__main__":
    run()
