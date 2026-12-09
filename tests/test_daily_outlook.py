import numpy as np
import pandas as pd

from app.inference import ModelBundle, daily_outlook_at, seasonal_daily_outlook


class _HourModel:
    def __init__(self, offset: float):
        self.offset = offset
        self.seen = []

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        self.seen.append(features.copy())
        return features["hour"].to_numpy(dtype=float) + self.offset


def _calibration():
    aggregates = ("daily_mean", "night_00_05", "morning_06_11", "afternoon_12_17", "evening_18_23")
    return {
        "sources": {
            "historical_forecast": {
                "horizons": {
                    f"{horizon}h": {
                        "aggregates": {
                            name: {"2024_test": {"conformal_delta_ug_m3": 2.0}}
                            for name in aggregates
                        }
                    }
                    for horizon in (24, 48)
                }
            }
        }
    }


def test_daily_outlook_aggregates_complete_local_days_and_uses_target_minus_horizon():
    now = pd.Timestamp("2024-01-15 01:00")
    index = pd.date_range(now - pd.Timedelta(hours=48), now + pd.Timedelta(hours=24), freq="h", name="timestamp")
    weather = pd.DataFrame(
        {
            "era5_temp": 20.0,
            "era5_rh": 70.0,
            "era5_ws": 2.0,
            "era5_wd": 180.0,
            "era5_precip": 0.0,
            "era5_pressure": 1000.0,
        },
        index=index,
    )
    point = {h: _HourModel(10.0) for h in (24, 48)}
    q10 = {h: _HourModel(8.0) for h in (24, 48)}
    q90 = {h: _HourModel(12.0) for h in (24, 48)}
    models = ModelBundle(
        point=point,
        q10=q10,
        q90=q90,
        deltas={24: 0.0, 48: 0.0},
        feature_columns=["era5_temp", "era5_temp_lag_24h", "hour"],
        horizon_gate={"24h": {"status": "passed"}, "48h": {"status": "low_confidence"}},
    )

    result = daily_outlook_at(weather, now, models=models, calibration=_calibration())

    tomorrow = pd.Timestamp("2024-01-16")
    day_after = pd.Timestamp("2024-01-17")
    assert result["outlooks"]["24h"]["target_date"] == tomorrow
    assert result["outlooks"]["48h"]["target_date"] == day_after
    daily = result["outlooks"]["24h"]["aggregates"]
    assert daily["daily_mean"]["point"] == 21.5
    assert daily["daily_mean"]["lower"] == 17.5
    assert daily["daily_mean"]["upper"] == 25.5
    assert daily["night_00_05"]["point"] == 12.5
    # Target midnight through 23:00 is issued at the matching hours one day earlier.
    assert point[24].seen[0]["hour"].tolist() == list(range(24))
    assert point[24].seen[0]["era5_temp_lag_24h"].notna().all()
    assert "pm25_current" not in models.feature_columns


def test_seasonal_daily_outlook_averages_the_24_month_hour_train_means():
    result = seasonal_daily_outlook(pd.Timestamp("2024-07-16"))
    assert set(result) == {"daily_mean", "night_00_05", "morning_06_11", "afternoon_12_17", "evening_18_23"}
    assert result["daily_mean"]["point"] > 0


def test_operational_mix_uses_2023_calibration_delta_for_closest_visit_time():
    now = pd.Timestamp("2024-01-15 01:00")
    index = pd.date_range(now - pd.Timedelta(hours=48), now + pd.Timedelta(hours=24), freq="h", name="timestamp")
    weather = pd.DataFrame(
        {"era5_temp": 20.0, "era5_rh": 70.0, "era5_ws": 2.0, "era5_wd": 180.0,
         "era5_precip": 0.0, "era5_pressure": 1000.0}, index=index
    )
    models = ModelBundle(
        point={h: _HourModel(10.0) for h in (24, 48)},
        q10={h: _HourModel(8.0) for h in (24, 48)},
        q90={h: _HourModel(12.0) for h in (24, 48)},
        deltas={24: 0.0, 48: 0.0},
        feature_columns=["era5_temp", "era5_temp_lag_24h", "hour"],
    )
    report = {
        "forecast_vs_past_mix": {
            visit: {"horizons": {
                f"{h}h": {
                    aggregate: {"conformal_delta_ug_m3_calibrated_on_2023": 7.5}
                    for aggregate in ("daily_mean", "night_00_05", "morning_06_11", "afternoon_12_17", "evening_18_23")
                }
                for h in (24, 48)
            }}
            for visit in ("visit_01:00", "visit_15:00")
        }
    }
    output = daily_outlook_at(weather, now, models=models, calibration=report)
    assert output["outlooks"]["24h"]["aggregates"]["daily_mean"]["delta"] == 7.5
    assert output["outlooks"]["24h"]["aggregates"]["daily_mean"]["lower"] == 12.0
