"""Train and evaluate separate CAMS-input Set A models for live-source study.

The PM experiment input is the Mendeley Dhaka-district CAMS series. Historical
weather is Open-Meteo Archive default Best Match (not explicitly selected ERA5). Validation
and test PM inputs use Open-Meteo CAMS Global because that is the source the app
can query. All source timestamps are shifted only by the train-selected lag, so
each feature at issue time t uses a CAMS valid timestamp no later than t.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import f1_score

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_SEED, REPORTS_DIR, ROOT_DIR
from src.features.build_features import (
    FEATURE_COLS_A,
    build_features,
    get_season_name,
    pm25_to_epa_category,
)
from src.models.train import fit_seasonal_and_phi

MENDELEY_PATH = ROOT_DIR / "data/raw/mendeley_dhaka_era5/dhaka_hourly_core_2015_2025.parquet"
OPENMETEO_CACHE = ROOT_DIR / "data/raw/openmeteo/cams_global_darussalam_2023_2024.json"
ALIGNMENT_LAG_HOURS = 2
TRAIN_END = pd.Timestamp("2022-12-29 23:00")
VAL_START = pd.Timestamp("2023-01-01 00:00")
VAL_END = pd.Timestamp("2023-12-29 23:00")
TEST_START = pd.Timestamp("2024-01-01 00:00")
TEST_END = pd.Timestamp("2024-12-31 23:00")
PARAM_GRID = (
    {"num_leaves": 31, "learning_rate": 0.05, "n_estimators": 300, "min_child_samples": 50},
    {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 400, "min_child_samples": 50},
    {"num_leaves": 31, "learning_rate": 0.03, "n_estimators": 500, "min_child_samples": 100},
)


def _model(params: dict, *, objective: str = "regression", alpha: float | None = None) -> LGBMRegressor:
    kwargs = dict(params)
    if objective == "quantile":
        kwargs.update(objective="quantile", alpha=alpha)
    return LGBMRegressor(
        **kwargs,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )


def _load_sources() -> tuple[pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    mend = pd.read_parquet(MENDELEY_PATH)
    mend = mend.loc[mend["district"].eq("Dhaka")].copy()
    mend_index = (
        pd.to_datetime(mend["datetime_utc"], utc=True)
        .dt.tz_convert("Asia/Dhaka")
        .dt.tz_localize(None)
    )
    mendley_pm = pd.Series(mend["pm2_5_ug_m3"].to_numpy(), index=mend_index, name="pm25").sort_index()

    payload = json.loads(OPENMETEO_CACHE.read_text(encoding="utf-8"))
    open_index = pd.to_datetime(payload["hourly"]["time"])
    openmeteo_pm = pd.Series(payload["hourly"]["pm2_5"], index=open_index, name="pm25").sort_index()

    dar = pd.read_parquet(PROCESSED_DIR / "darussalam_hourly_clean.parquet").sort_index()
    weather = pd.read_parquet(PROCESSED_DIR / "openmeteo_era5_darussalam.parquet").sort_index()
    return mendley_pm, openmeteo_pm, dar, weather


def _shift_to_issue_time(series: pd.Series) -> pd.Series:
    shifted = series.copy()
    shifted.index = shifted.index + pd.Timedelta(hours=ALIGNMENT_LAG_HOURS)
    return shifted[~shifted.index.duplicated(keep="last")].sort_index()


def _make_features(
    source_pm: pd.Series,
    dar: pd.DataFrame,
    weather: pd.DataFrame,
) -> pd.DataFrame:
    aligned = _shift_to_issue_time(source_pm).reindex(dar.index)
    feature_frame = build_features(
        pd.DataFrame({"pm25": aligned}, index=dar.index), weather, include_targets=False
    )
    for horizon in (24, 48):
        feature_frame[f"target_pm25_{horizon}h"] = dar["pm25"].shift(-horizon)
    return feature_frame


def _cat_ids(values: np.ndarray) -> np.ndarray:
    names = [row[0] for row in __import__("src.config", fromlist=["EPA_PM25_CATEGORIES"]).EPA_PM25_CATEGORIES]
    mapping = {name: i for i, name in enumerate(names)}
    return np.array([mapping[pm25_to_epa_category(float(v))[0]] for v in values], dtype=int)


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float | int]:
    pred = np.clip(np.asarray(pred, dtype=float), 0, None)
    y = np.asarray(y, dtype=float)
    true_cat, pred_cat = _cat_ids(y), _cat_ids(pred)
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(y - pred))),
        "within_1_category_pct": float(np.mean(np.abs(true_cat - pred_cat) <= 1) * 100),
        "exact_category_accuracy_pct": float(np.mean(true_cat == pred_cat) * 100),
        "f1_at_55_5": float(f1_score(y >= 55.5, pred >= 55.5, zero_division=0)),
    }


def _season_rows(index: pd.DatetimeIndex, y: np.ndarray, pred: np.ndarray) -> dict:
    result = {"Overall": _metrics(y, pred)}
    seasons = np.array([get_season_name(ts.month) for ts in index])
    for season in ("Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"):
        mask = seasons == season
        if mask.any():
            result[season] = _metrics(y[mask], pred[mask])
    return result


def _baseline_predictions(
    source_pm_aligned: pd.Series,
    issue_times: pd.DatetimeIndex,
    seasonal_map: dict,
    global_mean: float,
    phi: float,
    horizon: int,
) -> np.ndarray:
    pm = source_pm_aligned.ffill(limit=3)
    seas = pd.Series(
        [seasonal_map.get((ts.month, ts.hour), global_mean) for ts in pm.index], index=pm.index
    )
    anomaly = (pm - seas).rolling(24, min_periods=12).mean().reindex(issue_times).to_numpy()
    target_times = issue_times + pd.Timedelta(hours=horizon)
    target_seas = np.array([seasonal_map.get((ts.month, ts.hour), global_mean) for ts in target_times])
    return np.clip(target_seas + phi * anomaly, 0, None)



def _source_seasonal_map(source_pm: pd.Series) -> tuple[dict, float]:
    train = source_pm.loc[:TRAIN_END].dropna()
    by_slot = train.groupby([train.index.month, train.index.hour]).mean().to_dict()
    return by_slot, float(train.mean())


def _cam_damped_parameters(
    train_input_pm: pd.Series,
    dar: pd.DataFrame,
    horizon: int,
    station_seasonal: dict,
    station_global_mean: float,
) -> dict:
    """Fit a source-centered CAMS anomaly damping factor using train-only targets."""
    source_map, source_mean = _source_seasonal_map(train_input_pm)
    source = train_input_pm.loc[:TRAIN_END].sort_index().ffill(limit=3)
    source_season = pd.Series(
        [source_map.get((ts.month, ts.hour), source_mean) for ts in source.index],
        index=source.index,
    )
    source_anomaly_24 = (source - source_season).rolling(24, min_periods=12).mean()
    target_raw = dar["pm25"].shift(-horizon)
    target_times = dar.index + pd.Timedelta(hours=horizon)
    target_season = pd.Series(
        [station_seasonal.get((ts.month, ts.hour), station_global_mean) for ts in target_times],
        index=dar.index,
    )
    target_anomaly = target_raw - target_season
    train_mask = (
        (dar.index <= TRAIN_END)
        & (target_times <= TRAIN_END)
        & target_anomaly.notna()
        & source_anomaly_24.reindex(dar.index).notna()
    )
    x = source_anomaly_24.reindex(dar.index)[train_mask].to_numpy(dtype=float)
    y = target_anomaly[train_mask].to_numpy(dtype=float)
    phi = float(np.clip(np.dot(x, y) / max(np.dot(x, x), 1e-12), 0.0, 1.0))
    return {
        "source_seasonal_mean": source_map,
        "source_global_mean": source_mean,
        "station_seasonal_mean": station_seasonal,
        "station_global_mean": station_global_mean,
        "phi": phi,
        "n_train": int(len(x)),
    }


def _cam_damped_predict(
    source_aligned: pd.Series,
    issue_index: pd.DatetimeIndex,
    horizon: int,
    params: dict,
) -> np.ndarray:
    source = source_aligned.sort_index().ffill(limit=3)
    source_season = pd.Series(
        [params["source_seasonal_mean"].get((ts.month, ts.hour), params["source_global_mean"]) for ts in source.index],
        index=source.index,
    )
    anomaly = (source - source_season).rolling(24, min_periods=12).mean().reindex(issue_index).to_numpy()
    targets = issue_index + pd.Timedelta(hours=horizon)
    seasonal = np.asarray([
        params["station_seasonal_mean"].get((ts.month, ts.hour), params["station_global_mean"])
        for ts in targets
    ])
    return np.clip(seasonal + params["phi"] * anomaly, 0, None)

def _weekly_bootstrap_delta(
    index: pd.DatetimeIndex, y: np.ndarray, pred: np.ndarray, base: np.ndarray
) -> list[float]:
    delta = np.abs(pred - y) - np.abs(base - y)
    iso = index.isocalendar()
    labels = (iso.year.astype(str) + "-" + iso.week.astype(str)).to_numpy()
    unique = np.unique(labels)
    groups = [np.flatnonzero(labels == week) for week in unique]
    rng = np.random.default_rng(RANDOM_SEED)
    samples = np.empty(2000, dtype=float)
    for i in range(len(samples)):
        chosen = rng.integers(0, len(groups), size=len(groups))
        rows = np.concatenate([groups[j] for j in chosen])
        samples[i] = float(delta[rows].mean())
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def _correction(mendley: pd.Series, dar: pd.DataFrame) -> dict[str, float]:
    aligned = _shift_to_issue_time(mendley).reindex(dar.index)
    pairs = pd.concat([aligned.rename("x"), dar["pm25"].rename("y")], axis=1, sort=False).sort_index()
    tr = pairs.loc[:TRAIN_END].dropna()
    slope, intercept = np.polyfit(tr["x"].to_numpy(), tr["y"].to_numpy(), 1)
    return {"intercept": float(intercept), "slope": float(slope), "n_train": int(len(tr))}


def _alignment_curve(series: pd.Series, target: pd.Series, start: str, end: str) -> list[dict]:
    rows = []
    left = target.loc[start:end]
    for lag in range(-3, 4):
        x = series.copy()
        x.index = x.index + pd.Timedelta(hours=lag)
        joined = pd.concat([left.rename("target"), x.rename("input")], axis=1, sort=False).dropna()
        rows.append({"lag_hours_input_to_target": lag, "n": int(len(joined)), "correlation": float(joined["target"].corr(joined["input"]))})
    return rows


def _coverage_metrics(y: np.ndarray, q10: np.ndarray, q90: np.ndarray, delta: float, index: pd.DatetimeIndex) -> dict:
    lo = np.maximum(0, q10 - delta)
    hi = np.maximum(lo, q90 + delta)
    result = {"Overall": {"coverage_pct": float(np.mean((y >= lo) & (y <= hi)) * 100), "mean_width": float(np.mean(hi - lo)), "n": int(len(y))}}
    seasons = np.array([get_season_name(ts.month) for ts in index])
    for season in ("Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"):
        mask = seasons == season
        if mask.any():
            result[season] = {"coverage_pct": float(np.mean((y[mask] >= lo[mask]) & (y[mask] <= hi[mask])) * 100), "mean_width": float(np.mean(hi[mask] - lo[mask])), "n": int(mask.sum())}
    return result


def run() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    mendley_pm, openmeteo_pm, dar, weather = _load_sources()
    mend_aligned = _shift_to_issue_time(mendley_pm)
    open_aligned = _shift_to_issue_time(openmeteo_pm)

    # Construct a historical CAMS training stream then replace 2023 onward with
    # the source that will be queried by the app, preserving causality at every t.
    hybrid = mendley_pm.copy()
    hybrid = hybrid.loc[hybrid.index < VAL_START]
    hybrid = pd.concat([hybrid, openmeteo_pm.loc[openmeteo_pm.index >= VAL_START]], sort=False)
    hybrid = hybrid[~hybrid.index.duplicated(keep="last")].sort_index()
    feat_hybrid = _make_features(hybrid, dar, weather)
    feat_mend = _make_features(mendley_pm, dar, weather)
    feat_open = _make_features(openmeteo_pm, dar, weather)
    original = pd.read_parquet(PROCESSED_DIR / "darussalam_features.parquet").sort_index()

    corr = _correction(mendley_pm, dar)
    corrected = openmeteo_pm * corr["slope"] + corr["intercept"]
    feat_corrected = _make_features(corrected, dar, weather)

    backtests = {}
    drift = {}
    for h in (24, 48):
        tcol = f"target_pm25_{h}h"
        test_idx = pd.DatetimeIndex(
            original.index[
                (original["split"] == "test")
                & original[tcol].notna()
                & original["pm25_current"].notna()
            ],
            name="timestamp",
        )
        # Keep the project's established measured-input/baseline common rows,
        # then intersect with valid API-source input for exact comparison rows.
        measured_baseline = _baseline_predictions(
            dar["pm25"], test_idx,
            *fit_seasonal_and_phi(dar, TRAIN_END, h)[0:3], h,
        )
        test_idx = test_idx[np.isfinite(measured_baseline)]
        mask = (
            dar["pm25"].shift(-h).reindex(test_idx).notna()
            & _shift_to_issue_time(openmeteo_pm).reindex(test_idx).notna()
        )
        source_for_baseline = _shift_to_issue_time(openmeteo_pm)
        preliminary_ix = test_idx[mask.to_numpy()]
        station_map, station_mean, _ = fit_seasonal_and_phi(dar, TRAIN_END, h)
        cam_parameters = _cam_damped_parameters(mend_aligned, dar, h, station_map, station_mean)
        preliminary_base = _cam_damped_predict(
            source_for_baseline, preliminary_ix, h, cam_parameters
        )
        ix = preliminary_ix[np.isfinite(preliminary_base)]
        y = dar["pm25"].shift(-h).reindex(ix).to_numpy(dtype=float)
        base_model = joblib.load(MODELS_DIR / f"lgbm_{h}h_set_A.joblib")
        # Ensure outputs are scored on exactly the same test timestamps.
        season_map, global_mean, phi = fit_seasonal_and_phi(dar, TRAIN_END, h)
        input_series = {"measured_darussalam": dar["pm25"], "raw_openmeteo_cams": open_aligned, "corrected_openmeteo_cams": _shift_to_issue_time(corrected)}
        conditions = {"measured_darussalam": original, "raw_openmeteo_cams": feat_open, "corrected_openmeteo_cams": feat_corrected}
        cam_parameters = _cam_damped_parameters(mend_aligned, dar, h, season_map, global_mean)
        base = _cam_damped_predict(input_series["raw_openmeteo_cams"], ix, h, cam_parameters)
        finite_base = np.isfinite(base)
        ix = ix[finite_base]
        y = y[finite_base]
        base = base[finite_base]
        rows = {}
        for label, feat in conditions.items():
            preds = np.clip(base_model.predict(feat.loc[ix, FEATURE_COLS_A]), 0, None)
            rows[label] = {"by_season": _season_rows(ix + pd.Timedelta(hours=h), y, preds), "predictions": preds.tolist()}
        backtests[f"{h}h"] = {
            "n_identical_rows": len(ix),
            "target_timestamp_season_metrics": {key: value["by_season"] for key, value in rows.items()},
            "damped_seasonal_cams_anomaly_by_season": _season_rows(ix + pd.Timedelta(hours=h), y, base),
            "damped_seasonal_cams_parameters": {"phi_train_only": cam_parameters["phi"], "n_train": cam_parameters["n_train"]},
        }

    # Calibrate linear concentration correction using only 2015-2022 and check 2023.
    corr_check = {}
    aligned_target = dar["pm25"]
    for year, source in ((2023, mend_aligned), (2023, open_aligned), (2024, open_aligned)):
        pairs = pd.concat([source.rename("x"), aligned_target.rename("y")], axis=1, sort=False).sort_index()
        sub = pairs.loc[f"{year}-01-01":f"{year}-12-31"].dropna()
        if sub.empty:
            continue
        raw = sub["x"].to_numpy()
        y = sub["y"].to_numpy()
        corr_check[f"{year}_{'mendeley' if source is mend_aligned else 'openmeteo'}"] = {
            "n": len(sub),
            "raw_mae": float(np.mean(np.abs(raw-y))),
            "corrected_mae": float(np.mean(np.abs((corr["intercept"]+corr["slope"]*raw)-y))),
            "raw_bias": float(np.mean(raw-y)),
            "corrected_bias": float(np.mean(corr["intercept"]+corr["slope"]*raw-y)),
        }

    # Train separate Set A LightGBM point/quantile models, validate/tune on 2023,
    # and touch the 2024 test data once after all decisions are frozen.
    live_results = {}
    for h in (24, 48):
        tcol = f"target_pm25_{h}h"
        tr_ix = feat_hybrid.index[(feat_hybrid.index <= TRAIN_END) & feat_hybrid[tcol].notna() & feat_hybrid["pm25_current"].notna()]
        va_ix = feat_hybrid.index[(feat_hybrid.index >= VAL_START) & (feat_hybrid.index <= VAL_END) & feat_hybrid[tcol].notna() & feat_hybrid["pm25_current"].notna()]
        te_ix = pd.DatetimeIndex(
            original.index[
                (original["split"] == "test")
                & original[tcol].notna()
                & original["pm25_current"].notna()
            ],
            name="timestamp",
        )
        official_base = _baseline_predictions(
            dar["pm25"], te_ix,
            *fit_seasonal_and_phi(dar, TRAIN_END, h)[0:3], h,
        )
        te_ix = te_ix[np.isfinite(official_base)]
        te_ix = te_ix[
            _shift_to_issue_time(openmeteo_pm).reindex(te_ix).notna().to_numpy()
            & feat_hybrid[tcol].reindex(te_ix).notna().to_numpy()
        ]
        Xtr = feat_hybrid.loc[tr_ix, FEATURE_COLS_A]
        ytr = feat_hybrid.loc[tr_ix, tcol].to_numpy(dtype=float)
        Xva = feat_hybrid.loc[va_ix, FEATURE_COLS_A]
        yva = feat_hybrid.loc[va_ix, tcol].to_numpy(dtype=float)
        Xte = feat_hybrid.loc[te_ix, FEATURE_COLS_A]
        yte = feat_hybrid.loc[te_ix, tcol].to_numpy(dtype=float)
        test_target_idx = te_ix + pd.Timedelta(hours=h)
        best = None
        params_scores = []
        for params in PARAM_GRID:
            candidate = _model(params)
            candidate.fit(Xtr, ytr)
            pv = np.clip(candidate.predict(Xva), 0, None)
            score = float(np.mean(np.abs(yva-pv)))
            params_scores.append({"params": params, "validation_mae": score})
            if best is None or score < best[0]:
                best = (score, params)
        params = dict(best[1])
        point = _model(params).fit(Xtr, ytr)
        q10_model = _model(params, objective="quantile", alpha=0.1).fit(Xtr, ytr)
        q90_model = _model(params, objective="quantile", alpha=0.9).fit(Xtr, ytr)
        q10_va = q10_model.predict(Xva)
        q90_va = q90_model.predict(Xva)
        scores = np.maximum(q10_va-yva, yva-q90_va)
        delta = float(max(0.0, np.quantile(scores, 0.9, method="higher")))
        pte = np.clip(point.predict(Xte), 0, None)
        q10_te, q90_te = q10_model.predict(Xte), q90_model.predict(Xte)
        ytest_metrics = _season_rows(test_target_idx, yte, pte)
        y_base_input = _shift_to_issue_time(openmeteo_pm)
        seas_map, gmean, phi = fit_seasonal_and_phi(dar, TRAIN_END, h)
        cam_params = _cam_damped_parameters(mend_aligned, dar, h, seas_map, gmean)
        cam_damped = _cam_damped_predict(y_base_input, te_ix, h, cam_params)
        seasonal = np.asarray([seas_map.get((ts.month, ts.hour), gmean) for ts in test_target_idx])
        persistence = np.clip(y_base_input.reindex(te_ix).to_numpy(dtype=float), 0, None)
        baseline_predictions = {
            "seasonal_mean_month_hour": seasonal,
            "damped_seasonal_plus_cams_anomaly": cam_damped,
            "cams_persistence": persistence,
        }
        baseline_metrics = {name: _season_rows(test_target_idx, yte, values) for name, values in baseline_predictions.items()}
        best_baseline_name = min(baseline_metrics, key=lambda name: baseline_metrics[name]["Overall"]["mae"])
        base = baseline_predictions["damped_seasonal_plus_cams_anomaly"]
        base_metrics = baseline_metrics["damped_seasonal_plus_cams_anomaly"]
        best_base = baseline_predictions[best_baseline_name]
        ci = _weekly_bootstrap_delta(te_ix, yte, pte, best_base)
        point_minus_base = float(np.mean(np.abs(pte-yte)) - np.mean(np.abs(best_base-yte)))
        live_bundle = {
            "model": point,
            "q10_model": q10_model,
            "q90_model": q90_model,
            "conformal_delta": delta,
            "feature_columns": FEATURE_COLS_A,
            "horizon_hours": h,
            "input_source": "Open-Meteo CAMS Global PM2.5; two-hour timestamp alignment",
            "alignment_lag_hours": ALIGNMENT_LAG_HOURS,
        }
        joblib.dump(live_bundle, MODELS_DIR / f"live_{h}h.joblib")
        live_results[f"{h}h"] = {
            "n_train": len(tr_ix), "n_validation": len(va_ix), "n_test": len(te_ix),
            "selected_params": params, "validation_grid": params_scores,
            "test": ytest_metrics, "damped_seasonal_baseline": base_metrics,
            "live_available_baselines": baseline_metrics,
            "best_live_available_baseline": best_baseline_name,
            "mae_difference_model_minus_best_baseline": point_minus_base,
            "weekly_block_bootstrap_95pct_ci_difference": ci,
            "conformal_delta": delta,
            "conformal_coverage_by_season": _coverage_metrics(yte, q10_te, q90_te, delta, test_target_idx),
        }

    # Year-wise source error drift; validity remains paired on identical local-hour rows.
    for year in range(2015, 2025):
        source = open_aligned if year >= 2023 else mend_aligned
        pair = pd.concat([source.rename("source"), dar["pm25"].rename("target")], axis=1, sort=False).sort_index()
        sub = pair.loc[f"{year}-01-01":f"{year}-12-31"].dropna()
        if len(sub):
            drift[str(year)] = {
                "source": "openmeteo_cams_global" if year >= 2023 else "mendeley_dhaka_district_cams",
                "n": int(len(sub)),
                "bias": float((sub.source-sub.target).mean()),
                "mae": float((sub.source-sub.target).abs().mean()),
                "correlation": float(sub.source.corr(sub.target)),
            }

    # API-Mendeley product comparison on common hours and all seven relative lags.
    same = pd.concat([mendley_pm.rename("mendeley"), openmeteo_pm.rename("openmeteo")], axis=1, sort=False).sort_index().dropna()
    product_seasons = {}
    for season in ("Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"):
        smask = np.array([get_season_name(ts.month) == season for ts in same.index])
        sub = same.loc[smask]
        if len(sub):
            diff = sub.openmeteo - sub.mendeley
            product_seasons[season] = {
                "n": int(len(sub)),
                "bias_openmeteo_minus_mendeley": float(diff.mean()),
                "mae": float(diff.abs().mean()),
                "correlation": float(sub.openmeteo.corr(sub.mendeley)),
            }
    product = {
        "n_same_hour": len(same),
        "same_hour_correlation": float(same.mendeley.corr(same.openmeteo)),
        "openmeteo_minus_mendeley_bias": float((same.openmeteo-same.mendeley).mean()),
        "same_hour_mae": float((same.openmeteo-same.mendeley).abs().mean()),
        "by_season": product_seasons,
        "lag_curve_openmeteo_vs_mendeley": _alignment_curve(openmeteo_pm, mendley_pm, "2023-01-01", "2024-12-31"),
    }
    result = {
        "source": {
            "dataset": "Rahman et al. (2026), Mendeley htz4fhttr4 v1, CC BY 4.0",
            "spatial_unit": "Dhaka district ADM2 area-weighted series (nearest available unit; not a Darussalam point/grid-cell monitor)",
            "mendeley_pm_valid_time": "datetime_utc converted to Asia/Dhaka; series has no per-row CAMS initialization/lead metadata in the canonical hourly file",
            "openmeteo": "CAMS Global at returned grid 23.800003, 90.399994; historical API returns valid-time values without initialization/lead metadata",
            "point_in_time_rule": "Feature timestamp t uses only source PM timestamps <= t; selected shift maps source valid time t-2h to model input t. Weather features use Open-Meteo Archive default Best Match through t. The era5_* feature names are legacy.",
            "lead_cycle_limit": "CAMS Global upstream issues 00 and 12 UTC runs twice daily with a five-day forecast horizon; Open-Meteo interpolates native 3-hour CAMS Global output to hourly. Neither the Mendeley canonical hourly file nor Open-Meteo's historical response exposes a per-row initialization time, so the exact cycle and lead for each historical value cannot be recovered. For a current API response, Open-Meteo serves the latest available run; its Air Quality response still does not expose a per-row run id or lead.",
        },
        "alignment": {
            "train_selected_lag_hours": ALIGNMENT_LAG_HOURS,
            "definition": "positive k means source PM timestamp t-k is aligned to Darussalam timestamp t",
            "mendeley_vs_darussalam_2015_2022": _alignment_curve(mendley_pm, dar["pm25"], "2015-07-01", "2022-12-29"),
            "mendeley_vs_darussalam_2023": _alignment_curve(mendley_pm, dar["pm25"], "2023-01-01", "2023-12-31"),
            "mendeley_vs_darussalam_2024": _alignment_curve(mendley_pm, dar["pm25"], "2024-01-01", "2024-12-31"),
            "openmeteo_vs_darussalam_2023": _alignment_curve(openmeteo_pm, dar["pm25"], "2023-01-01", "2023-12-31"),
            "openmeteo_vs_darussalam_2024": _alignment_curve(openmeteo_pm, dar["pm25"], "2024-01-01", "2024-12-31"),
        },
        "openmeteo_vs_mendeley": product,
        "correction": {**corr, "validation_checks": corr_check},
        "deployed_set_a_backtest": backtests,
        "live_compatible_models": live_results,
        "annual_source_error_drift": drift,
        "openaq": {"skipped": True, "reason": "OPENAQ_API_KEY is not set; no OpenAQ calls were made."},
    }
    gate = {
        h: {
            "best_live_available_baseline": result["live_compatible_models"][h]["best_live_available_baseline"],
            "baseline_mae": result["live_compatible_models"][h]["live_available_baselines"][result["live_compatible_models"][h]["best_live_available_baseline"]]["Overall"]["mae"],
            "live_mae": result["live_compatible_models"][h]["test"]["Overall"]["mae"],
            "ci": result["live_compatible_models"][h]["weekly_block_bootstrap_95pct_ci_difference"],
            "passes": result["live_compatible_models"][h]["weekly_block_bootstrap_95pct_ci_difference"][1] < 0.0,
            "status": "passed" if result["live_compatible_models"][h]["weekly_block_bootstrap_95pct_ci_difference"][1] < 0.0 else "low_confidence",
            "reason": None if result["live_compatible_models"][h]["weekly_block_bootstrap_95pct_ci_difference"][1] < 0.0 else "No demonstrated improvement over the seasonal average; paired 95% CI includes zero.",
        }
        for h in ("24h", "48h")
    }
    result["live_source_decision"] = {
        "rule": "A horizon passes only when the paired weekly-block 95% CI for live-minus-best-live-baseline MAE is fully below zero.",
        "horizons": gate,
        "horizon_pass": {h: v["passes"] for h, v in gate.items()},
        "passed": bool(gate["24h"]["passes"]),
        "outcome": "24h demonstrated; 48h low confidence" if gate["24h"]["passes"] and not gate["48h"]["passes"] else "See per-horizon CI gate",
    }
    (MODELS_DIR / "live_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    output = run()
    print(json.dumps({"source": output["source"], "alignment": output["alignment"], "openmeteo_vs_mendeley": output["openmeteo_vs_mendeley"], "correction": output["correction"], "deployed_set_a_backtest": {k: {"n": v["n_identical_rows"], "metrics": v["target_timestamp_season_metrics"], "baseline": v["damped_seasonal_cams_anomaly_by_season"]} for k, v in output["deployed_set_a_backtest"].items()}, "live_compatible_models": {k: {kk: vv for kk,vv in v.items() if "predictions" not in kk} for k,v in output["live_compatible_models"].items()}, "annual_source_error_drift": output["annual_source_error_drift"], "openaq": output["openaq"]}, indent=2))
