"""Live Set A inference helpers shared by the Streamlit UI and parity tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import EPA_PM25_CATEGORIES, MODELS_DIR
from src.features.build_features import FEATURE_COLS_A, build_features, pm25_to_epa_category

HORIZONS = (24, 48)


@dataclass(frozen=True)
class ModelBundle:
    point: dict[int, Any]
    q10: dict[int, Any]
    q90: dict[int, Any]
    deltas: dict[int, float]
    feature_columns: list[str] | None = None
    horizon_gate: dict[str, dict[str, Any]] = field(default_factory=dict)
    interval_label: str | None = None


@lru_cache(maxsize=1)
def load_models() -> ModelBundle:
    """Load the point and outer-quantile models once per Python process."""
    import json

    with (MODELS_DIR / "metrics.json").open(encoding="utf-8") as f:
        metrics = json.load(f)
    point = {h: joblib.load(MODELS_DIR / f"best_model_{h}h.joblib") for h in HORIZONS}
    q10 = {h: joblib.load(MODELS_DIR / f"quantile_{h}h_q10.joblib") for h in HORIZONS}
    q90 = {h: joblib.load(MODELS_DIR / f"quantile_{h}h_q90.joblib") for h in HORIZONS}
    deltas = {h: float(metrics["horizons"][f"{h}h"]["quantile_cqr_delta"]) for h in HORIZONS}
    for model in [*point.values(), *q10.values(), *q90.values()]:
        names = list(model.booster_.feature_name())
        if names != FEATURE_COLS_A:
            raise ValueError("A saved model does not match FEATURE_COLS_A in order")
    return ModelBundle(point=point, q10=q10, q90=q90, deltas=deltas)


@lru_cache(maxsize=1)
def load_live_models() -> ModelBundle:
    """Load live models when the 24h CI gate passes; retain per-horizon confidence."""
    import json

    metrics_path = MODELS_DIR / "live_metrics.json"
    with metrics_path.open(encoding="utf-8") as f:
        metrics = json.load(f)
    decision = metrics.get("live_source_decision", {})
    horizon_gate = decision.get("horizons", {})
    if not horizon_gate.get("24h", {}).get("passes", decision.get("passed", False)):
        raise RuntimeError("Live forecasts are held out because the 24h 2024 CI gate failed")
    bundles = {h: joblib.load(MODELS_DIR / f"live_{h}h.joblib") for h in HORIZONS}
    for horizon, bundle in bundles.items():
        features = bundle.get("feature_columns")
        if not features or any(column not in FEATURE_COLS_A for column in features):
            raise ValueError(f"The live {horizon}h model has invalid feature columns")
        if int(bundle.get("alignment_lag_hours", -1)) != 0:
            raise ValueError(f"The live {horizon}h model has an unexpected weather/calendar feature alignment")
    return ModelBundle(
        point={h: bundles[h]["model"] for h in HORIZONS},
        q10={h: bundles[h]["q10_model"] for h in HORIZONS},
        q90={h: bundles[h]["q90_model"] for h in HORIZONS},
        deltas={h: float(bundles[h]["conformal_delta"]) for h in HORIZONS},
        feature_columns=list(bundles[24]["feature_columns"]),
        horizon_gate=horizon_gate,
        interval_label=bundles[24].get("interval_label", "Likely range (about 80%)"),
    )


@lru_cache(maxsize=1)
def live_models_gate_passed() -> bool:
    """Return whether both saved CAMS models beat baseline on the 2024 test."""
    import json

    try:
        with (MODELS_DIR / "live_metrics.json").open(encoding="utf-8") as f:
            metrics = json.load(f)
    except (OSError, ValueError):
        return False
    decision = metrics.get("live_source_decision", {})
    horizons = decision.get("horizons", {})
    return bool(horizons.get("24h", {}).get("passes", decision.get("passed", False)))


def seasonal_baseline_forecast(issue_time: pd.Timestamp, horizon: int) -> dict[str, Any]:
    """Return the train-fitted month/hour seasonal mean without using PM inputs."""
    import json

    with (MODELS_DIR / "live_metrics.json").open(encoding="utf-8") as f:
        metrics = json.load(f)
    means = metrics.get("fallback_seasonal_mean_by_month_hour", {})
    target = pd.Timestamp(issue_time) + pd.Timedelta(hours=horizon)
    key = f"{target.month}-{target.hour}"
    if key not in means:
        raise KeyError(f"No train-fitted seasonal mean for target month/hour {key}")
    value = float(means[key])
    category, color, advice = pm25_to_epa_category(value)
    return {
        "horizon": horizon,
        "target_timestamp": target,
        "point": value,
        "category": category,
        "color": color,
        "advice": advice,
        "alert": value >= EPA_PM25_CATEGORIES[3][1],
        "baseline_label": "Seasonal mean (month/hour)",
    }


def hourly_input_grid(
    df_pm25: pd.DataFrame,
    df_weather: pd.DataFrame,
    now: pd.Timestamp,
    periods: int = 168,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reindex inputs to a continuous hourly grid and exclude rows after now."""
    now = pd.Timestamp(now)
    if now.tzinfo is not None:
        raise ValueError("now must be a timezone-naive training timestamp")
    now = now.floor("h")
    index = pd.date_range(end=now, periods=periods, freq="h", name="timestamp")

    pm = df_pm25.copy()
    weather = df_weather.copy()
    pm.index = pd.DatetimeIndex(pm.index)
    weather.index = pd.DatetimeIndex(weather.index)
    if pm.index.tz is not None or weather.index.tz is not None:
        raise ValueError("input indexes must be timezone-naive local hour-ending timestamps")
    pm = pm.loc[pm.index <= now].sort_index()
    weather = weather.loc[weather.index <= now].sort_index()
    pm = pm[~pm.index.duplicated(keep="last")].reindex(index)
    weather = weather[~weather.index.duplicated(keep="last")].reindex(index)
    if "pm25" not in pm.columns:
        pm["pm25"] = np.nan
    pm["pm25"] = pd.to_numeric(pm["pm25"], errors="coerce").astype("float64")
    for col in ("era5_temp", "era5_rh", "era5_ws", "era5_wd", "era5_precip", "era5_pressure"):
        if col not in weather.columns:
            weather[col] = np.nan
        weather[col] = pd.to_numeric(weather[col], errors="coerce").astype("float64")
    return pm[["pm25"]], weather[["era5_temp", "era5_rh", "era5_ws", "era5_wd", "era5_precip", "era5_pressure"]]


def forecast_at(
    df_pm25: pd.DataFrame,
    df_weather: pd.DataFrame,
    now: pd.Timestamp,
    models: ModelBundle | None = None,
) -> dict[str, Any]:
    """Build Set A features and return point/interval/category data per horizon."""
    models = models or load_models()
    now = pd.Timestamp(now).floor("h")
    pm_grid, weather_grid = hourly_input_grid(df_pm25, df_weather, now)
    features = build_features(pm_grid, weather_grid, include_targets=False)
    if now not in features.index:
        raise ValueError("now is outside the prepared hourly input grid")
    feature_columns = models.feature_columns or FEATURE_COLS_A
    x = features.loc[[now], feature_columns]
    missing = [name for name in feature_columns if pd.isna(x.iloc[0][name])]
    forecasts: dict[str, Any] = {}
    for horizon in HORIZONS:
        point_raw = float(models.point[horizon].predict(x)[0])
        q10_raw = float(models.q10[horizon].predict(x)[0])
        q90_raw = float(models.q90[horizon].predict(x)[0])
        delta = models.deltas[horizon]

        # Apply CQR, clamp at zero, then sort the outer bounds to handle crossing.
        lo, hi = sorted((max(0.0, q10_raw - delta), max(0.0, q90_raw + delta)))
        headline = float(np.clip(max(0.0, point_raw), lo, hi))
        category, color, advice = pm25_to_epa_category(headline)
        q90_category = pm25_to_epa_category(hi)[0]
        category_order = [row[0] for row in EPA_PM25_CATEGORIES]
        could_reach = q90_category if category_order.index(q90_category) > category_order.index(category) else None
        forecasts[f"{horizon}h"] = {
            "horizon": horizon,
            "target_timestamp": now + pd.Timedelta(hours=horizon),
            "point": headline,
            "q10": lo,
            "q90": hi,
            "category": category,
            "color": color,
            "advice": advice,
            "could_reach_category": could_reach,
            "alert": headline >= EPA_PM25_CATEGORIES[3][1],
            "raw_point": point_raw,
            "raw_q10": q10_raw,
            "raw_q90": q90_raw,
            "delta": delta,
            "interval_label": models.interval_label,
            "confidence_status": models.horizon_gate.get(f"{horizon}h", {}).get("status", "not_assessed"),
            "confidence_reason": models.horizon_gate.get(f"{horizon}h", {}).get("reason"),
        }
    warnings_out = []
    if missing:
        warnings_out.append(f"{len(missing)} of {len(feature_columns)} weather/calendar model inputs are missing; LightGBM handles missing values, but forecast quality may be lower.")
    if pd.isna(weather_grid.loc[now, "era5_temp"]):
        warnings_out.append("Weather is unavailable at the forecast issue time.")
    if pd.isna(weather_grid.loc[now - pd.Timedelta(hours=24), "era5_temp"]):
        warnings_out.append("Weather is unavailable 24 hours before the forecast issue time.")
    return {"now": now, "features": x, "forecasts": forecasts, "warnings": warnings_out}


DAY_PART_HOURS = {
    "Night (00–05)": tuple(range(0, 6)),
    "Morning (06–11)": tuple(range(6, 12)),
    "Afternoon (12–17)": tuple(range(12, 18)),
    "Evening (18–23)": tuple(range(18, 24)),
}


def daily_outlook_at(
    df_weather: pd.DataFrame,
    now: pd.Timestamp,
    *,
    models: ModelBundle | None = None,
    calibration: dict | None = None,
) -> dict[str, Any]:
    """Predict each hour of tomorrow and the following day, then aggregate.

    The model's issue timestamp for each target hour remains target minus its
    24h or 48h horizon. Forecast weather at those issue timestamps is allowed
    to be in the future relative to the current clock: it is available from the
    weather forecast API. No PM values are used in the model features.
    """
    now = pd.Timestamp(now)
    if now.tzinfo is not None:
        raise ValueError("now must be a timezone-naive Asia/Dhaka timestamp")
    now = now.floor("h")
    models = models or load_live_models()
    if calibration is None:
        import json

        with (MODELS_DIR.parent / "reports" / "operational_daily_weather_validation.json").open(encoding="utf-8") as f:
            calibration = json.load(f)

    weather = df_weather.copy().sort_index()
    weather.index = pd.DatetimeIndex(weather.index)
    if weather.index.tz is not None:
        raise ValueError("weather timestamps must be timezone-naive Asia/Dhaka hour-ending labels")
    weather = weather.loc[~weather.index.duplicated(keep="last")]
    if not weather.empty:
        hourly_index = pd.date_range(weather.index.min(), weather.index.max(), freq="h", name="timestamp")
        weather = weather.reindex(hourly_index)
    required_weather = ["era5_temp", "era5_rh", "era5_ws", "era5_wd", "era5_precip", "era5_pressure"]
    missing_weather = [column for column in required_weather if column not in weather]
    if missing_weather:
        raise ValueError(f"Weather input is missing model columns: {', '.join(missing_weather)}")
    pm_empty = pd.DataFrame({"pm25": np.nan}, index=weather.index)
    features = build_features(pm_empty, weather, include_targets=False)
    feature_columns = models.feature_columns or FEATURE_COLS_A
    if any(column not in features for column in feature_columns):
        raise ValueError("Weather feature rows do not match the deployed live model")

    result: dict[str, Any] = {}
    for horizon, day_offset in ((24, 1), (48, 2)):
        target_date = now.normalize() + pd.Timedelta(days=day_offset)
        targets = pd.date_range(target_date, periods=24, freq="h", name="timestamp")
        issues = targets - pd.Timedelta(hours=horizon)
        absent = issues[~issues.isin(features.index)]
        if len(absent):
            raise ValueError(f"Weather forecast does not cover all {horizon}h issue times")
        x = features.reindex(issues).loc[:, feature_columns]
        if x.isna().all(axis=1).any():
            raise ValueError(f"Weather inputs are missing for one or more {horizon}h issue times")
        point = np.maximum(0.0, np.asarray(models.point[horizon].predict(x), dtype=float))
        q10 = np.asarray(models.q10[horizon].predict(x), dtype=float)
        q90 = np.asarray(models.q90[horizon].predict(x), dtype=float)
        raw_lower, raw_upper = np.minimum(q10, q90), np.maximum(q10, q90)
        hourly = pd.DataFrame({"point": point, "raw_lower": raw_lower, "raw_upper": raw_upper}, index=targets)
        # The live UI combines past-side weather with forecast values for
        # issue hours later than the current local hour. This follow-up audit
        # calibrated representative 01:00 and 15:00 mixes. Use the nearer
        # tested mix for other clock hours, so interval calibration follows
        # the current operational source rather than the old all-archive run.
        if "forecast_vs_past_mix" in calibration:
            visit = "visit_01:00" if now.hour < 8 else "visit_15:00"
            horizon_report = calibration["forecast_vs_past_mix"][visit]["horizons"][f"{horizon}h"]
            calibration_split = "2023_validation"
            delta_key = "conformal_delta_ug_m3_calibrated_on_2023"
        else:
            horizon_report = calibration["sources"]["historical_forecast"]["horizons"][f"{horizon}h"]["aggregates"]
            calibration_split = "2024_test"
            delta_key = "conformal_delta_ug_m3"
        aggregates: dict[str, Any] = {}
        part_hours = {
            "night_00_05": DAY_PART_HOURS["Night (00–05)"],
            "morning_06_11": DAY_PART_HOURS["Morning (06–11)"],
            "afternoon_12_17": DAY_PART_HOURS["Afternoon (12–17)"],
            "evening_18_23": DAY_PART_HOURS["Evening (18–23)"],
        }
        for name, hours in {"daily_mean": tuple(range(24)), **part_hours}.items():
            subset = hourly.loc[hourly.index.hour.isin(hours)]
            if delta_key == "conformal_delta_ug_m3_calibrated_on_2023":
                delta = float(horizon_report[name][delta_key])
            else:
                delta = float(horizon_report[name][calibration_split][delta_key])
            prediction = float(subset["point"].mean())
            lower = max(0.0, float(subset["raw_lower"].mean()) - delta)
            upper = max(lower, float(subset["raw_upper"].mean()) + delta)
            category, color, _ = pm25_to_epa_category(prediction)
            aggregates[name] = {
                "point": prediction,
                "lower": lower,
                "upper": upper,
                "delta": delta,
                "category": category,
                "color": color,
            }
        result[f"{horizon}h"] = {
            "horizon": horizon,
            "target_date": target_date,
            "aggregates": aggregates,
            "confidence_status": models.horizon_gate.get(f"{horizon}h", {}).get("status", "not_assessed"),
            "confidence_reason": models.horizon_gate.get(f"{horizon}h", {}).get("reason"),
        }
    return {"now": now, "outlooks": result}


def seasonal_daily_outlook(target_date: pd.Timestamp) -> dict[str, Any]:
    """Aggregate train-period month/hour means for a calendar date."""
    import json

    with (MODELS_DIR / "live_metrics.json").open(encoding="utf-8") as f:
        metrics = json.load(f)
    means = metrics["fallback_seasonal_mean_by_month_hour"]
    result = {}
    part_hours = {
        "night_00_05": DAY_PART_HOURS["Night (00–05)"],
        "morning_06_11": DAY_PART_HOURS["Morning (06–11)"],
        "afternoon_12_17": DAY_PART_HOURS["Afternoon (12–17)"],
        "evening_18_23": DAY_PART_HOURS["Evening (18–23)"],
    }
    for name, hours in {"daily_mean": tuple(range(24)), **part_hours}.items():
        values = [float(means[f"{target_date.month}-{hour}"]) for hour in hours]
        point = float(np.mean(values))
        category, color, _ = pm25_to_epa_category(point)
        result[name] = {"point": point, "category": category, "color": color}
    return result
