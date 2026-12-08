import numpy as np
import pandas as pd

from src.features.build_features import build_features


def test_weekend_feature_currently_flags_friday_through_sunday():
    index = pd.date_range("2024-06-03", "2024-06-09 23:00", freq="h")
    pm = pd.DataFrame({"pm25": np.ones(len(index))}, index=index)
    weather = pd.DataFrame(
        {"era5_temp": 30.0, "era5_rh": 70.0, "era5_ws": 2.0, "era5_wd": 180.0,
         "era5_precip": 0.0, "era5_pressure": 1000.0},
        index=index,
    )
    features = build_features(pm, weather, include_targets=False)
    assert features.loc["2024-06-07 12:00", "is_weekend"] == 1  # Friday
    assert features.loc["2024-06-08 12:00", "is_weekend"] == 1  # Saturday
    # Current code is dayofweek >= 4, so Sunday is also marked. This mismatch
    # is documented; the model is not retrained as requested.
    assert features.loc["2024-06-09 12:00", "is_weekend"] == 1  # Sunday, currently misclassified
