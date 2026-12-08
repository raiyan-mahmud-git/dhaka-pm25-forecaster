import json
from pathlib import Path

import joblib


def test_live_intervals_use_the_selected_80_percent_calibration():
    metrics = json.loads(Path("models/live_metrics.json").read_text(encoding="utf-8"))
    assert metrics["interval_label"] == "Likely range (about 80%)"
    assert metrics["post_monsoon_definition"] == "October only (month 10), per src.features.build_features.get_season_name."
    for horizon in ("24h", "48h"):
        row = metrics["live_compatible_models"][horizon]
        calibrations = row["interval_calibrations"]
        assert set(calibrations) == {"80", "90"}
        assert row["interval_label"] == "Likely range (about 80%)"
        assert row["conformal_delta"] == calibrations["80"]["delta"]
        assert joblib.load(f"models/live_{horizon}.joblib")["conformal_delta"] == row["conformal_delta"]
        oct_cov = calibrations["80"]["splits"]["2024_test"]["by_month"]["10"]["coverage_pct"]
        assert oct_cov < 70.0
