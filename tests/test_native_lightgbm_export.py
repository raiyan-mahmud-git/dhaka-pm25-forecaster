import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import Booster

from app.data_sources import parse_openmeteo_cams_payload, parse_openmeteo_payload
from app.inference import forecast_at, load_live_models


def test_native_lightgbm_text_models_match_joblib_on_recorded_live_cases():
    fixture = json.loads(Path("tests/fixtures/openmeteo_live_parity_2024.json").read_text(encoding="utf-8"))
    live = load_live_models()
    native = {
        (h, name): Booster(model_file=f"models/live_native_text/live_{h}h_{name}.txt")
        for h in (24, 48)
        for name in ("point", "q10", "q90")
    }
    for case in fixture["cases"]:
        now = pd.Timestamp(case["issue_time"])
        pm = parse_openmeteo_cams_payload(case["air_quality_response"], now)
        weather = parse_openmeteo_payload(case["weather_response"])
        features = forecast_at(pm, weather, now, models=live)["features"]
        x = features.loc[[now], live.feature_columns]
        for h in (24, 48):
            for name, model in (("point", live.point[h]), ("q10", live.q10[h]), ("q90", live.q90[h])):
                expected = model.predict(x)
                actual = native[(h, name)].predict(x.to_numpy())
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
