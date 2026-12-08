"""Train deployable live models on weather/calendar features only."""
from __future__ import annotations

import json
import shutil
import joblib
import numpy as np
import pandas as pd
from src.config import MODELS_DIR, PROCESSED_DIR, TRAIN_END
from src.features.build_features import FEATURE_COLS_A
from src.models.train import fit_seasonal_and_phi
from src.models.train_live_compatible import (
    VAL_START, VAL_END, _coverage_metrics, _load_sources, _make_features,
    _model, _season_rows, _shift_to_issue_time,
)


def model_feature_columns(include_pm_features: bool = False) -> list[str]:
    """Feature switch: keep PM features modular for a future measured source."""
    if include_pm_features:
        return list(FEATURE_COLS_A)
    return [name for name in FEATURE_COLS_A if not name.startswith("pm25_")]


def run() -> dict:
    mend, openmeteo, dar, weather = _load_sources()
    hybrid = mend.loc[mend.index < VAL_START]
    hybrid = pd.concat([hybrid, openmeteo.loc[openmeteo.index >= VAL_START]], sort=False)
    hybrid = hybrid[~hybrid.index.duplicated(keep="last")].sort_index()
    features = _make_features(hybrid, dar, weather)
    original = pd.read_parquet(PROCESSED_DIR / "darussalam_features.parquet").sort_index()
    columns = model_feature_columns(include_pm_features=False)
    ablation = json.loads((MODELS_DIR / "live_ablation.json").read_text(encoding="utf-8"))
    results = {}
    for horizon in (24, 48):
        key = f"{horizon}h"
        target = f"target_pm25_{horizon}h"
        train_end = pd.Timestamp(TRAIN_END)
        train_idx = features.index[
            (features.index <= train_end)
            & (features.index + pd.Timedelta(hours=horizon) <= train_end)
            & features[target].notna()
        ]
        val_idx = features.index[
            (features.index >= VAL_START) & (features.index <= VAL_END)
            & features[target].notna()
        ]
        y_train = features.loc[train_idx, target].to_numpy(float)
        y_val = features.loc[val_idx, target].to_numpy(float)
        params = ablation["horizons"][key]["variants"]["weather_calendar_only"]["selected_params"]
        point = _model(params).fit(features.loc[train_idx, columns], y_train)
        q10 = _model(params, objective="quantile", alpha=0.1).fit(features.loc[train_idx, columns], y_train)
        q90 = _model(params, objective="quantile", alpha=0.9).fit(features.loc[train_idx, columns], y_train)
        q10_val = q10.predict(features.loc[val_idx, columns])
        q90_val = q90.predict(features.loc[val_idx, columns])
        conformal_scores = np.maximum(q10_val-y_val, y_val-q90_val)
        conformal_deltas = {
            str(target_pct): float(max(0.0, np.quantile(conformal_scores, target_pct / 100, method="higher")))
            for target_pct in (80, 90)
        }
        # The deployed range targets 80% marginal coverage; keep the 90% option
        # in metrics for transparent comparison, without changing the model heads.
        conformal_delta = conformal_deltas["80"]
        from src.models.audit_live_model import _test_rows
        test_idx = _test_rows(original, dar, horizon)
        y_test = features[target].reindex(test_idx).to_numpy(float)
        pred_test = np.clip(point.predict(features.loc[test_idx, columns]), 0, None)
        q10_test, q90_test = q10.predict(features.loc[test_idx, columns]), q90.predict(features.loc[test_idx, columns])
        test_target_index = test_idx + pd.Timedelta(hours=horizon)
        train_seasonal, train_global, _ = fit_seasonal_and_phi(dar, train_end, horizon)
        bundle = {
            "model": point,
            "q10_model": q10,
            "q90_model": q90,
            "conformal_delta": conformal_delta,
            "conformal_deltas": conformal_deltas,
            "feature_columns": columns,
            "horizon_hours": horizon,
            "input_source": "Open-Meteo weather forecast variables + calendar only; no PM2.5 input",
            "alignment_lag_hours": 0,
            "feature_variant": "weather_calendar_only",
            "seasonal_baseline_mean_by_month_hour": {
                f"{m}-{h}": float(v) for (m,h),v in train_seasonal.items()
            },
            "seasonal_baseline_global_mean": train_global,
        }
        full_path = MODELS_DIR / f"live_{horizon}h.joblib"
        full_backup = MODELS_DIR / f"live_full_{horizon}h.joblib"
        if full_path.exists() and not full_backup.exists():
            shutil.copy2(full_path, full_backup)
        joblib.dump(bundle, full_path)
        actual = _season_rows(test_target_index, y_test, pred_test)
        output_low = q10_test-conformal_delta
        output_high = q90_test+conformal_delta
        output_low = np.maximum(0, np.minimum(output_low, output_high))
        output_high = np.maximum(output_low, output_high)
        coverage = _coverage_metrics(y_test, q10_test, q90_test, conformal_delta, test_target_index)
        results[key] = {
            "n_train": len(train_idx),
            "n_validation": len(val_idx),
            "n_test": len(test_idx),
            "selected_params": params,
            "conformal_delta": conformal_delta,
            "conformal_deltas": conformal_deltas,
            "validation_mae": float(np.mean(np.abs(y_val-np.clip(point.predict(features.loc[val_idx, columns]),0,None)))),
            "test": actual,
            "validation_conformal_coverage": _coverage_metrics(y_val, q10_val, q90_val, conformal_delta, val_idx + pd.Timedelta(hours=horizon)),
            "conformal_coverage": coverage,
            "feature_columns": columns,
            "full_backup": full_backup.name,
        }
    path=MODELS_DIR/"live_weather_calendar_training.json"
    path.write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2))
    return results

if __name__ == "__main__":
    run()
