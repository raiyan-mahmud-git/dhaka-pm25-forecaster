"""Audit live-compatible CAMS models against aligned alternatives.

This does not retrain or overwrite any model artifact. It writes verified
comparison metrics to models/live_metrics.json for the app gate and reports.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, PROCESSED_DIR, TRAIN_END
from src.features.build_features import FEATURE_COLS_A
from src.models.train import (
    fit_seasonal_and_phi,
    predict_baselines,
)
from src.models.train_live_compatible import (
    _cam_damped_parameters,
    _cam_damped_predict,
    _cat_ids,
    _load_sources,
    _make_features,
    _metrics,
    _season_rows,
    _shift_to_issue_time,
    _weekly_bootstrap_delta,
)


def _test_rows(original: pd.DataFrame, dar: pd.DataFrame, horizon: int) -> pd.DatetimeIndex:
    target_col = f"target_pm25_{horizon}h"
    eligible = original.loc[
        (original["split"] == "test")
        & original[target_col].notna()
        & original["pm25_current"].notna()
    ]
    season_map, global_mean, phi = fit_seasonal_and_phi(dar, pd.Timestamp(TRAIN_END), horizon)
    reference = predict_baselines(
        eligible, dar, season_map, global_mean, phi, horizon
    )["damped_seasonal_anomaly"]
    return pd.DatetimeIndex(eligible.index[np.isfinite(reference)], name="timestamp")


def _seasonal_mean_predict(
    issue_index: pd.DatetimeIndex,
    horizon: int,
    seasonal_map: dict,
    global_mean: float,
) -> np.ndarray:
    target_times = issue_index + pd.Timedelta(hours=horizon)
    return np.asarray([
        seasonal_map.get((ts.month, ts.hour), global_mean) for ts in target_times
    ], dtype=float)


def _pm_scenario_rows(
    source_aligned: pd.Series,
    issue_index: pd.DatetimeIndex,
    missing_hours: int,
    replacement_lag_hours: int | None,
) -> pd.DataFrame:
    """Rebuild the PM feature recipe for local outages at each issue time."""
    lookback = 168
    offsets = np.arange(-(lookback - 1), 1, dtype=np.int64)
    issue_ns = issue_index.asi8[:, None]
    requested_ns = issue_ns + offsets[None, :] * pd.Timedelta(hours=1).value
    source_ns = source_aligned.index.asi8
    positions = np.searchsorted(source_ns, requested_ns)
    valid = positions < len(source_ns)
    valid &= source_ns[np.minimum(positions, len(source_ns) - 1)] == requested_ns
    raw = np.full(requested_ns.shape, np.nan, dtype=float)
    values = source_aligned.to_numpy(dtype=float)
    raw[valid] = values[positions[valid]]

    if replacement_lag_hours is None:
        raw[:, -missing_hours:] = np.nan
    else:
        replace_ns = requested_ns[:, -missing_hours:] - replacement_lag_hours * pd.Timedelta(hours=1).value
        replace_pos = np.searchsorted(source_ns, replace_ns)
        replace_valid = replace_pos < len(source_ns)
        replace_valid &= source_ns[np.minimum(replace_pos, len(source_ns) - 1)] == replace_ns
        replacement = np.full(replace_ns.shape, np.nan, dtype=float)
        replacement[replace_valid] = values[replace_pos[replace_valid]]
        raw[:, -missing_hours:] = replacement

    # Match pandas ffill(limit=3) from build_features row by row.
    filled = raw.copy()
    last = np.full(len(issue_index), np.nan)
    gap = np.zeros(len(issue_index), dtype=np.int8)
    for col in range(lookback):
        good = np.isfinite(filled[:, col])
        last[good] = filled[good, col]
        gap[good] = 0
        missing = ~good
        gap[missing] += 1
        fill = missing & (gap <= 3) & np.isfinite(last)
        filled[fill, col] = last[fill]

    result: dict[str, np.ndarray] = {"pm25_current": filled[:, -1]}
    for lag in (1, 3, 6, 12, 24, 48):
        result[f"pm25_lag_{lag}h"] = filled[:, -1 - lag]
    for hours, min_count in ((6, 3), (12, 6), (24, 12), (48, 24), (168, 72)):
        window = filled[:, -hours:]
        count = np.isfinite(window).sum(axis=1)
        total = np.nansum(window, axis=1)
        mean = total / np.maximum(count, 1)
        mean[count < min_count] = np.nan
        result[f"pm25_roll_mean_{hours}h"] = mean
    window24 = filled[:, -24:]
    count24 = np.isfinite(window24).sum(axis=1)
    mean24 = np.nansum(window24, axis=1) / np.maximum(count24, 1)
    sumsq24 = np.nansum((window24 - mean24[:, None]) ** 2, axis=1)
    std24 = np.sqrt(sumsq24 / np.maximum(count24 - 1, 1))
    std24[count24 < 12] = np.nan
    result["pm25_roll_std_24h"] = std24
    result["pm25_diff_24h"] = result["pm25_current"] - result["pm25_lag_24h"]
    return pd.DataFrame(result, index=issue_index)


def _run_audit() -> dict:
    mendley, openmeteo, dar, weather = _load_sources()
    original = pd.read_parquet(PROCESSED_DIR / "darussalam_features.parquet").sort_index()
    mend_aligned = _shift_to_issue_time(mendley)
    open_aligned = _shift_to_issue_time(openmeteo)
    results: dict = {}
    scenario_results: dict = {}
    model_input_comparison: dict = {}
    live_vs_baseline_cis: dict = {}
    baseline_parameters: dict = {}
    prior_metrics_path = MODELS_DIR / "live_metrics.json"
    prior_metrics = json.loads(prior_metrics_path.read_text(encoding="utf-8"))

    for horizon in (24, 48):
        key = f"{horizon}h"
        target_col = f"target_pm25_{horizon}h"
        issue_index = _test_rows(original, dar, horizon)
        # These are the exact established comparison rows requested.
        if len(issue_index) != ({24: 6401, 48: 6095}[horizon]):
            raise ValueError(f"Expected fixed {horizon}h common rows, got {len(issue_index)}")
        for series_name, source in (("Open-Meteo", open_aligned), ("Mendeley", mend_aligned)):
            if source.reindex(issue_index).isna().any():
                raise ValueError(f"{series_name} source has missing values on the fixed {horizon}h test rows")

        y = dar["pm25"].shift(-horizon).reindex(issue_index).to_numpy(dtype=float)
        target_index = issue_index + pd.Timedelta(hours=horizon)
        station_map, station_mean, station_phi = fit_seasonal_and_phi(
            dar, pd.Timestamp(TRAIN_END), horizon
        )
        station_baseline = predict_baselines(
            original.loc[issue_index], dar, station_map, station_mean, station_phi, horizon
        )["damped_seasonal_anomaly"]
        seasonal = _seasonal_mean_predict(issue_index, horizon, station_map, station_mean)
        cam_params = _cam_damped_parameters(
            mend_aligned, dar, horizon, station_map, station_mean
        )
        baseline_parameters[key] = {
            "station_damped_phi": station_phi,
            "cam_damped_phi_train_only": cam_params["phi"],
            "cam_damped_train_n": cam_params["n_train"],
            "cam_anomaly_centering": "Mendeley CAMS input minus its own train-only (month,hour) climatology; target climatology is measured Darussalam train-only mean",
        }
        cam_damped = _cam_damped_predict(open_aligned, issue_index, horizon, cam_params)
        persistence = np.clip(open_aligned.reindex(issue_index).to_numpy(dtype=float), 0, None)

        live_bundle = joblib.load(MODELS_DIR / f"live_{horizon}h.joblib")
        live_model = live_bundle["model"]
        live_open_features = _make_features(openmeteo, dar, weather)
        live_mend_features = _make_features(mendley, dar, weather)
        live_open_pred = np.clip(live_model.predict(live_open_features.loc[issue_index, FEATURE_COLS_A]), 0, None)
        live_mend_pred = np.clip(live_model.predict(live_mend_features.loc[issue_index, FEATURE_COLS_A]), 0, None)
        station_model = joblib.load(MODELS_DIR / f"lgbm_{horizon}h_set_A.joblib")
        station_pred = np.clip(station_model.predict(original.loc[issue_index, FEATURE_COLS_A]), 0, None)

        baseline_preds = {
            "seasonal_mean_month_hour": seasonal,
            "damped_seasonal_plus_cams_anomaly": cam_damped,
            "cams_persistence": persistence,
            "original_damped_station_anomaly_reference": station_baseline,
        }
        rows: dict[str, dict] = {}
        for label, pred in [
            *baseline_preds.items(),
            ("station_input_set_A_reference", station_pred),
            ("live_model_openmeteo_inputs", live_open_pred),
        ]:
            rows[label] = _metrics(y, pred)
        rows["live_model_mendeley_inputs"] = _metrics(y, live_mend_pred)

        baseline_cis = {}
        for name in (
            "seasonal_mean_month_hour",
            "damped_seasonal_plus_cams_anomaly",
            "cams_persistence",
            "original_damped_station_anomaly_reference",
        ):
            baseline_cis[name] = _weekly_bootstrap_delta(
                issue_index, y, live_open_pred, baseline_preds[name]
            )
        live_available = (
            "seasonal_mean_month_hour",
            "damped_seasonal_plus_cams_anomaly",
            "cams_persistence",
        )
        best_name = min(live_available, key=lambda name: rows[name]["mae"])
        gate_pass = rows["live_model_openmeteo_inputs"]["mae"] < rows[best_name]["mae"]

        results[key] = {
            "n_identical_rows": len(issue_index),
            "issue_start": str(issue_index.min()),
            "issue_end": str(issue_index.max()),
            "target_season_metrics": {
                name: _season_rows(target_index, y, pred)
                for name, pred in [
                    *baseline_preds.items(),
                    ("station_input_set_A_reference", station_pred),
                    ("live_model_openmeteo_inputs", live_open_pred),
                    ("live_model_mendeley_inputs", live_mend_pred),
                ]
            },
            "overall_metrics": rows,
            "live_openmeteo_minus_baseline_weekly_block_bootstrap_95pct_ci": baseline_cis,
            "best_live_available_baseline": best_name,
            "live_gate_passes_best_baseline": bool(gate_pass),
        }
        live_vs_baseline_cis[key] = baseline_cis
        model_input_comparison[key] = {
            "n": len(issue_index),
            "series_used_for_training": "Mendeley Dhaka-district CAMS inputs (2015–2022)",
            "validation_input_series": "Open-Meteo CAMS Global (2023); hyperparameters selected on validation MAE",
            "test_openmeteo": rows["live_model_openmeteo_inputs"],
            "test_mendeley": rows["live_model_mendeley_inputs"],
            "openmeteo_input_mean_offset_2023": float((open_aligned.loc["2023-01-01":"2023-12-31"] - mend_aligned.loc["2023-01-01":"2023-12-31"]).mean()),
            "openmeteo_input_mean_offset_2024": float((open_aligned.loc["2024-01-01":"2024-12-31"] - mend_aligned.loc["2024-01-01":"2024-12-31"]).mean()),
            "app_offset_adjustment_ug_m3": 0.0,
            "app_uses_raw_openmeteo": True,
        }

        # Robustness scenarios perturb the newest PM hours separately for every
        # test issue time; weather/calendar features are left unchanged.
        clean_features = live_open_features.loc[issue_index, FEATURE_COLS_A].copy()
        for hours in (1, 2, 3, 6, 12):
            for mode, lag in (("set_to_nan", None), ("replace_from_12h_earlier", 12)):
                pm_scenario = _pm_scenario_rows(open_aligned, issue_index, hours, lag)
                scenario_X = clean_features.copy()
                for col in pm_scenario.columns:
                    scenario_X[col] = pm_scenario[col]
                pred = np.clip(live_model.predict(scenario_X[FEATURE_COLS_A]), 0, None)
                metric = _metrics(y, pred)
                scenario_results.setdefault(key, {})[f"latest_{hours}h_{mode}"] = {
                    "metrics": metric,
                    "mae_change_vs_normal": float(metric["mae"] - rows["live_model_openmeteo_inputs"]["mae"]),
                }

    best_maes = {
        horizon: {
            "best_live_available_baseline": value["best_live_available_baseline"],
            "baseline_mae": value["overall_metrics"][value["best_live_available_baseline"]]["mae"],
            "live_model_mae": value["overall_metrics"]["live_model_openmeteo_inputs"]["mae"],
            "passes": value["live_gate_passes_best_baseline"],
            "bootstrap_ci_against_best": value["live_openmeteo_minus_baseline_weekly_block_bootstrap_95pct_ci"][value["best_live_available_baseline"]],
        }
        for horizon, value in results.items()
    }
    for horizon, values in best_maes.items():
        low, high = values["bootstrap_ci_against_best"]
        values["passes"] = high < 0.0
        values["status"] = "passed" if high < 0.0 else "low_confidence"
        values["ci_rule"] = "passed only when the paired weekly-block 95% CI for live-minus-baseline MAE is entirely below zero"
        values["passes"] = bool(values["passes"])
        values["reason"] = None if values["passes"] else "No demonstrated improvement over the seasonal average; the paired 95% CI includes zero."
    decision = {
        "rule": "Per horizon, mark the live model as demonstrated only when the paired weekly-block 95% CI for model-minus-best-live-baseline MAE is entirely below zero.",
        "horizons": best_maes,
        "horizon_pass": {h: v["passes"] for h, v in best_maes.items()},
        "passed": bool(best_maes["24h"]["passes"]),
        "outcome": "24h demonstrated; 48h low confidence" if best_maes["24h"]["passes"] and not best_maes["48h"]["passes"] else "See per-horizon CI gate",
    }
    audit = {
        "fixed_common_rows": {"24h": 6401, "48h": 6095},
        "seasonal_baseline_mean_by_month_hour": {
            f"{month}-{hour}": float(value)
            for (month, hour), value in dar.loc[:pd.Timestamp(TRAIN_END), "pm25"].dropna().groupby(
                [dar.loc[:pd.Timestamp(TRAIN_END), "pm25"].dropna().index.month,
                 dar.loc[:pd.Timestamp(TRAIN_END), "pm25"].dropna().index.hour]
            ).mean().items()
        },
        "baseline_parameters": baseline_parameters,
        "baseline_and_model_comparison": results,
        "openmeteo_vs_mendeley_model_input_comparison": model_input_comparison,
        "staleness_robustness": scenario_results,
        "gate": decision,
        "legacy_miscentered_baseline": {
            "description": "Earlier 42.62/39.80 damped baseline used station month-hour means to center raw CAMS PM input, and reused phi fitted only from station anomalies. This mixes CAMS and station climatologies and is replaced by the source-centered CAMS anomaly baseline.",
            "metrics": {
                h: prior_metrics["live_compatible_models"][h]["damped_seasonal_baseline"]["Overall"]
                for h in ("24h", "48h")
            },
        },
        "app_missing_input_behavior": "Open-Meteo null rows are marked no_reading. latest_valid_reading skips them and anchors forecast_at to the newest valid PM timestamp. The normal feature recipe forward-fills PM gaps for at most 3 hours; longer gaps remain NaN. Readings 6–24h old are labeled delayed; older than 24h hides live forecasts. The app does not backfill from 12h earlier beyond the standard 3-hour causal fill.",
        "openaq": {"skipped": True, "reason": "OPENAQ_API_KEY is not configured in environment or Streamlit secrets; no OpenAQ call was made."},
    }

    prior_metrics["verified_baseline_audit"] = audit
    for h in ("24h", "48h"):
        prior_metrics["live_compatible_models"][h]["best_live_available_baseline"] = best_maes[h]["best_live_available_baseline"]
        prior_metrics["live_compatible_models"][h]["weekly_block_bootstrap_95pct_ci_difference"] = best_maes[h]["bootstrap_ci_against_best"]
    prior_metrics["fallback_seasonal_mean_by_month_hour"] = audit["seasonal_baseline_mean_by_month_hour"]
    prior_metrics["live_source_decision"] = {
        "rule": decision["rule"],
        "horizons": best_maes,
        "horizon_pass": {h: v["passes"] for h, v in best_maes.items()},
        "passed": decision["passed"],
        "outcome": decision["outcome"],
        "best_live_available_baseline": {h: v["best_live_available_baseline"] for h, v in best_maes.items()},
        "paired_weekly_block_bootstrap_95pct_ci_vs_best": {h: v["bootstrap_ci_against_best"] for h, v in best_maes.items()},
    }
    prior_metrics_path.write_text(json.dumps(prior_metrics, indent=2), encoding="utf-8")
    audit_path = MODELS_DIR / "live_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    result = _run_audit()
    print(json.dumps({
        "baseline_and_model_comparison": {
            h: v["overall_metrics"] for h, v in result["baseline_and_model_comparison"].items()
        },
        "gate": result["gate"],
        "staleness_robustness": result["staleness_robustness"],
        "model_input_comparison": result["openmeteo_vs_mendeley_model_input_comparison"],
    }, indent=2))
