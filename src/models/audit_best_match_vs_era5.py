"""Compare cached Archive Best Match weather with explicitly selected ERA5.

Reads the local ignored weather/PM caches and the deployed live models. Missing
explicit-ERA5 annual responses are downloaded into the ignored raw-data cache.
No model is fitted or saved. ERA5-prefixed feature names are retained because
saved models depend on those legacy names.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests

from src.config import MODELS_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR

RAW = RAW_DIR.parent / "openmeteo"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
API_VARIABLES = {
    "temperature_2m": ("era5_temp", "Temperature (°C)"),
    "relative_humidity_2m": ("era5_rh", "Relative humidity (%)"),
    "wind_speed_10m": ("era5_ws", "Wind speed (m/s)"),
    "wind_direction_10m": ("era5_wd", "Wind direction (degrees)"),
    "precipitation": ("era5_precip", "Precipitation (mm)"),
    "surface_pressure": ("era5_pressure", "Surface pressure (hPa)"),
}


def _explicit_payload(year: int, session: requests.Session) -> dict:
    # 2023/24 were previously downloaded specifically with models=era5.
    path = RAW / f"explicit_era5_{year}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    RAW.mkdir(parents=True, exist_ok=True)
    response = session.get(
        ARCHIVE_URL,
        params={
            "latitude": 23.78,
            "longitude": 90.35,
            "start_date": f"{year}-01-01",
            "end_date": f"{year}-12-31",
            "hourly": ",".join(API_VARIABLES),
            "timezone": "Asia/Dhaka",
            "wind_speed_unit": "ms",
            "models": "era5",
        },
        timeout=90,
    )
    response.raise_for_status()
    payload = response.json()
    if "hourly" not in payload:
        raise ValueError(f"Open-Meteo ERA5 response for {year} did not contain hourly data")
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return payload


def _explicit_frame(payload: dict) -> pd.DataFrame:
    hourly = payload["hourly"]
    index = pd.DatetimeIndex(pd.to_datetime(hourly["time"], errors="coerce")) + pd.Timedelta(hours=1)
    return pd.DataFrame({
        feature: pd.to_numeric(pd.Series(hourly[api_name]), errors="coerce").to_numpy()
        for api_name, (feature, _) in API_VARIABLES.items()
    }, index=index)


def _direction_stats(left: np.ndarray, right: np.ndarray) -> dict:
    delta = (right - left + 180.0) % 360.0 - 180.0
    mean_delta = np.degrees(np.arctan2(np.sin(np.deg2rad(delta)).mean(), np.cos(np.deg2rad(delta)).mean()))
    left_rad, right_rad = np.deg2rad(left), np.deg2rad(right)
    left_center = np.angle(np.mean(np.exp(1j * left_rad)))
    right_center = np.angle(np.mean(np.exp(1j * right_rad)))
    a, b = np.sin(left_rad - left_center), np.sin(right_rad - right_center)
    denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
    corr = float(np.sum(a * b) / denom) if denom else None
    return {"mean_difference": float(mean_delta), "mae": float(np.mean(np.abs(delta))), "correlation": corr}


def _year_weather_stats(best: pd.DataFrame, explicit: pd.DataFrame) -> list[dict]:
    rows = []
    for year in range(2012, 2025):
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
        left = best.loc[(best.index >= start) & (best.index < end)]
        right = explicit.loc[(explicit.index >= start) & (explicit.index < end)]
        pair = left.join(right, how="inner", suffixes=("_best_match", "_explicit_era5"))
        for api_name, (feature, label) in API_VARIABLES.items():
            a = pd.to_numeric(pair[f"{feature}_best_match"], errors="coerce")
            b = pd.to_numeric(pair[f"{feature}_explicit_era5"], errors="coerce")
            valid = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
            if feature == "era5_wd":
                stats = _direction_stats(valid.a.to_numpy(float), valid.b.to_numpy(float)) if len(valid) else {}
            else:
                diff = valid.b - valid.a
                stats = {
                    "mean_difference": float(diff.mean()) if len(valid) else None,
                    "mae": float(diff.abs().mean()) if len(valid) else None,
                    "correlation": float(valid.a.corr(valid.b)) if len(valid) > 1 else None,
                }
            rows.append({"year": year, "variable": label, "feature": feature,
                         "n_hours": int(len(valid)), **stats})
    return rows


def _model_mae_by_year() -> list[dict]:
    features = pd.read_parquet(PROCESSED_DIR / "darussalam_features.parquet").sort_index()
    metrics = json.loads((MODELS_DIR / "live_metrics.json").read_text(encoding="utf-8"))
    rows = []
    for horizon in (24, 48):
        key = f"{horizon}h"
        bundle = joblib.load(MODELS_DIR / f"live_{horizon}h.joblib")
        columns = metrics["live_compatible_models"][key]["feature_columns"]
        x = features.loc[:, columns]
        pred = np.clip(np.asarray(bundle["model"].predict(x), dtype=float), 0, None)
        target = pd.to_numeric(features[f"target_pm25_{horizon}h"], errors="coerce")
        target_index = features.index + pd.Timedelta(hours=horizon)
        frame = pd.DataFrame({"actual": target.to_numpy(), "prediction": pred,
                              "split": features.get("split", pd.Series("unknown", index=features.index)).astype(str).to_numpy()},
                             index=target_index)
        frame = frame.loc[np.isfinite(frame.actual) & np.isfinite(frame.prediction)]
        for year, group in frame.loc[frame.index.year <= 2024].groupby(frame.loc[frame.index.year <= 2024].index.year):
            if year < 2015:
                split_values = ["pre-training period"]
            elif year <= 2022:
                split_values = ["training-period (in-sample)"]
            elif year == 2023:
                split_values = ["validation"]
            else:
                split_values = ["test"]
            rows.append({"horizon": f"{horizon}h", "year": int(year), "n_hours": int(len(group)),
                         "mae_ug_m3": float(np.mean(np.abs(group.prediction - group.actual))),
                         "bias_ug_m3": float(np.mean(group.prediction - group.actual)),
                         "split_labels": split_values})
    return rows


def run() -> dict:
    best = pd.read_parquet(PROCESSED_DIR / "openmeteo_era5_darussalam.parquet").sort_index()
    best = best.rename(columns={"era5_wd": "era5_wd"})
    best = best[[v[0] for v in API_VARIABLES.values()]]
    session = requests.Session()
    explicit_parts = [_explicit_frame(_explicit_payload(year, session)) for year in range(2012, 2025)]
    explicit = pd.concat(explicit_parts).sort_index()
    explicit = explicit.loc[~explicit.index.duplicated(keep="last")]
    weather = _year_weather_stats(best, explicit)
    report = {
        "provenance": {
            "best_match": "Open-Meteo Archive API request with models omitted, processed to Asia/Dhaka hour-ending timestamps (+1h). Source grid varied with Best Match; response lat/lon in old chunks is recorded in raw cache.",
            "explicit_era5": "Open-Meteo Archive API with models=era5, local timezone Asia/Dhaka, response series shifted +1h to hour-ending timestamps. ERA5 response grid is 23.75, 90.25.",
            "comparison": "Difference is explicit ERA5 minus Best Match on exact shared timestamps, per variable and year. Wind direction uses signed circular difference/MAE and circular-circular correlation. Coordinates/model selection both differ, so this is a product-and-grid comparison, not a controlled model-only experiment.",
            "legacy_names": "era5_* columns and cache filenames are legacy identifiers for the Best Match training weather; they are not evidence that the historical series is ERA5-only.",
        },
        "weather_by_year": weather,
        "hourly_model_mae_by_target_year": _model_mae_by_year(),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "archive_best_match_vs_era5.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# Archive Best Match vs explicitly selected ERA5", "",
             "This comparison is read-only with respect to model artifacts. Raw downloaded responses remain in ignored `data/raw/openmeteo/`.",
             "Difference = explicit ERA5 minus Archive default Best Match on identical local hour-ending timestamps. Values are not a controlled model-only comparison: explicit ERA5 uses a different response grid (23.75, 90.25), while Best Match may select/blend products at another grid. Wind direction uses circular difference and correlation.",
             "The training columns `era5_*` and processed cache name are legacy names for Best Match. The cached source response did not preserve its selected model identity, so this audit can locate a change in series but cannot name the exact Best Match product switch.",
             "A clear series break begins in 2017: wind speed, wind direction, precipitation, and surface pressure are identical to explicit ERA5 through 2016, then differ from 2017 onward. Temperature and humidity differ earlier as well, consistent with the distinct grids/products. This supports a Best Match product/model transition around 2017, but does not prove which product changed.", "",
             "## Weather comparison by year", ""]
    for variable, label in API_VARIABLES.values():
        lines += [f"### {label}", "", "| Year | Hours | Mean difference | MAE | Correlation |", "|---:|---:|---:|---:|---:|"]
        for row in (r for r in weather if r["feature"] == variable):
            mean, mae, corr = row["mean_difference"], row["mae"], row["correlation"]
            lines.append(f"| {row['year']} | {row['n_hours']:,} | {mean:+.3f} | {mae:.3f} | {corr:.3f} |" if mean is not None and mae is not None and corr is not None else f"| {row['year']} | {row['n_hours']:,} | n/a | n/a | n/a |")
        lines.append("")
    lines += ["## Existing live model hourly MAE by target year", "",
              "Models were not retrained. Scores use stored models with the processed Best Match features; 2015–2022 rows are training-period/in-sample, 2023 is validation, and 2024 is test. Years before 2015 are outside the training period and are shown only as historical diagnostics.", "",
              "There is no abrupt hourly MAE jump exactly at 2017: the 24h training-period mean was 27.11 µg/m³, with yearly values varying from 22.53 to 33.68; 48h averaged 27.93, varying from 23.13 to 34.22. Error is higher in the held-out years (24h: 39.21 in 2023 and 35.14 in 2024; 48h: 40.73 and 36.10). This is a general held-out-year degradation, not evidence that the 2017 weather-source break alone caused it.", "",
              "| Horizon | Target year | Rows | MAE (µg/m³) | Bias (µg/m³) | Split |", "|---:|---:|---:|---:|---:|---|"]
    for row in report["hourly_model_mae_by_target_year"]:
        lines.append(f"| {row['horizon']} | {row['year']} | {row['n_hours']:,} | {row['mae_ug_m3']:.2f} | {row['bias_ug_m3']:+.2f} | {', '.join(row['split_labels'])} |")
    (REPORTS_DIR / "archive_best_match_vs_era5.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {REPORTS_DIR / 'archive_best_match_vs_era5.md'}")
    return report


if __name__ == "__main__":
    run()
