from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.data_sources import parse_openmeteo_cams_payload, parse_openmeteo_payload
from app.inference import forecast_at, load_live_models
from src.features.build_features import FEATURE_COLS_A

FIXTURE = Path(__file__).parent / "fixtures" / "openmeteo_live_parity_2024.json"


def test_live_app_path_matches_training_features_on_winter_and_monsoon_snapshots():
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert data["weather_endpoint"] == "https://historical-forecast-api.open-meteo.com/v1/forecast"
    assert data["expected_features_source"].startswith("darussalam_features.parquet")
    assert len(data["cases"]) == 20
    assert {case["season"] for case in data["cases"]} == {"winter", "monsoon"}
    models = load_live_models()
    for case in data["cases"]:
        now = pd.Timestamp(case["issue_time"])
        pm = parse_openmeteo_cams_payload(case["air_quality_response"], now)
        weather = parse_openmeteo_payload(case["weather_response"])
        assert pm.index.max() <= now  # optional display values are clipped at issue time
        assert models.feature_columns and not any(name.startswith("pm25_") for name in models.feature_columns)
        result = forecast_at(pm, weather, now, models=models)
        assert all(v["interval_label"] == "Likely range (about 80%)" for v in result["forecasts"].values())
        actual = result["features"].loc[now, models.feature_columns]
        expected = case["expected_training_features"]
        for feature in models.feature_columns:
            if expected[feature] is None:
                assert pd.isna(actual[feature]), (case["issue_time"], feature)
            else:
                assert np.isclose(float(actual[feature]), float(expected[feature]), atol=1e-8), (case["issue_time"], feature)
        # CAMS PM is display-only: changing it cannot change selected model features or forecasts.
        altered = pm.copy()
        altered["pm25"] = altered["pm25"] + 500
        changed = forecast_at(altered, weather, now, models=models)
        pd.testing.assert_frame_equal(result["features"], changed["features"])
        assert {h: v["point"] for h, v in result["forecasts"].items()} == {h: v["point"] for h, v in changed["forecasts"].items()}
