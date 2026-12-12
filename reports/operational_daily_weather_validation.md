# Daily Outlook: Weather Source and Baseline Validation

## Source identity and the earlier zero-difference result

| Series | Endpoint | Cache | What the saved request tells us |
|---|---|---|---|
| Archive Best Match (training) | `https://archive-api.open-meteo.com/v1/archive` | `data/raw/openmeteo/era5_darussalam_*.json; processed as data/processed/openmeteo_era5_darussalam.parquet` | default Best Match (`models` omitted; `era5_*` is a legacy name) |
| Historical Forecast API | `https://historical-forecast-api.open-meteo.com/v1/forecast` | `data/raw/openmeteo_historical_forecast/historical_forecast_2022_warmup.json, historical_forecast_2023.json, historical_forecast_2024.json` | omitted; default Best Match |
| Explicit ERA5 comparison | `https://archive-api.open-meteo.com/v1/archive` | `data/raw/openmeteo/explicit_era5_2023.json and explicit_era5_2024.json (downloaded for this audit; local/ignored)` | models=era5 |
| Previous Runs API | `https://previous-runs-api.open-meteo.com/v1/forecast (endpoint inferred from cache name and previous_day1/previous_day2 fields; original URL/query is not stored)` | `data/raw/openmeteo/prev_runs_darussalam_2023-01-01_2023-12-31.json; prev_runs_darussalam_2024-01-01_2024-06-30.json; prev_runs_darussalam_2024-07-01_2025-01-03.json` | not preserved by the cache; API response contains no model identifier. Do not treat a specific provider/model as verified. |

The training cache file is named era5 but its Archive API request omitted models=era5. It returned default Best Match at the same 9 km grid as Historical Forecast. The two caches are exactly identical over 2023-2024. Explicit models=era5 uses the coarser 0.25 degree grid and yields distinct values. The equality was a duplicated Best Match series, not proof that Historical Forecast equals ERA5.

Open-Meteo's Historical Weather docs say the default Best Match combines IFS HRES, ERA5, and ERA5-Land. Its Historical Forecast docs describe a stitched archive of forecast outputs. The old training cache omitted a model pin, so its `era5` filename and metadata do not establish pure ERA5. [Historical Weather API docs](https://open-meteo.com/en/docs/historical-weather-api), [Historical Forecast API docs](https://open-meteo.com/en/docs/historical-forecast-api), [Previous Runs API docs](https://open-meteo.com/en/docs/previous-runs-api).

### Mean difference and correlation: explicit ERA5 vs Historical Forecast Best Match

Difference is Historical Forecast minus explicit ERA5 over the common 2023–2024 hour-ending rows. Wind is 10 m wind speed. Values are rounded; exact values are in the JSON.

| Variable | Common hours | Mean difference | MAE difference | Correlation |
|---|---:|---:|---:|---:|
| Temperature (°C) | 17544 | -0.526 | 1.365 | 0.954 |
| Relative humidity (%) | 17544 | -3.740 | 6.440 | 0.875 |
| Wind speed (m/s) | 17544 | +0.108 | 0.559 | 0.845 |
| Precipitation (mm) | 17544 | +0.008 | 0.268 | 0.316 |
| Surface pressure (hPa) | 17544 | -0.141 | 0.401 | 0.996 |

### Sample hours

Each value is explicit ERA5 / Historical Forecast Best Match (difference).

| Hour-ending timestamp (Asia/Dhaka) | Variable | ERA5 | Historical Forecast | Difference |
|---|---|---:|---:|---:|
| 2024-01-10 07:00 | Temperature (°C) | 14.20 | 11.70 | -2.50 |
| 2024-01-10 07:00 | Relative humidity (%) | 93.00 | 96.00 | +3.00 |
| 2024-01-10 07:00 | Wind speed (m/s) | 1.97 | 2.89 | +0.92 |
| 2024-01-10 07:00 | Precipitation (mm) | 0.00 | 0.00 | +0.00 |
| 2024-01-10 07:00 | Surface pressure (hPa) | 1014.90 | 1014.70 | -0.20 |
| 2024-07-15 13:00 | Temperature (°C) | 33.50 | 32.10 | -1.40 |
| 2024-07-15 13:00 | Relative humidity (%) | 71.00 | 68.00 | -3.00 |
| 2024-07-15 13:00 | Wind speed (m/s) | 5.66 | 5.13 | -0.53 |
| 2024-07-15 13:00 | Precipitation (mm) | 0.00 | 0.80 | +0.80 |
| 2024-07-15 13:00 | Surface pressure (hPa) | 1000.70 | 1000.70 | +0.00 |
| 2024-10-10 18:00 | Temperature (°C) | 30.00 | 27.10 | -2.90 |
| 2024-10-10 18:00 | Relative humidity (%) | 81.00 | 86.00 | +5.00 |
| 2024-10-10 18:00 | Wind speed (m/s) | 0.69 | 2.24 | +1.55 |
| 2024-10-10 18:00 | Precipitation (mm) | 0.00 | 0.00 | +0.00 |
| 2024-10-10 18:00 | Surface pressure (hPa) | 1006.80 | 1006.30 | -0.50 |
| 2024-12-10 23:00 | Temperature (°C) | 18.10 | 19.20 | +1.10 |
| 2024-12-10 23:00 | Relative humidity (%) | 92.00 | 85.00 | -7.00 |
| 2024-12-10 23:00 | Wind speed (m/s) | 1.98 | 2.65 | +0.67 |
| 2024-12-10 23:00 | Precipitation (mm) | 0.00 | 0.00 | +0.00 |
| 2024-12-10 23:00 | Surface pressure (hPa) | 1014.90 | 1015.00 | +0.10 |

The training default Best Match and Historical Forecast caches match exactly for all six cached weather fields over 2023–2024 (`r=1.000`, mean and maximum differences 0); this exact equality is a cache/model-selection property, not an independent operational-weather validation.

## Previous Runs day-1 and day-2 backtests

Each lead uses its own quantile delta calibrated on 2023 validation aggregates. For 2023, the cache supplies previous-run temperature only; the other five weather inputs are NaN and are left missing for LightGBM. For 2024, the previous-run cache supplies all six weather variables on returned rows. All baselines use the same complete target days within each split/source.

| Source | Split | Horizon | Aggregate | Days | Model / seasonal MAE | Paired 95% CI ΔMAE | 2024 80% coverage overall |
|---|---|---:|---|---:|---:|---|---:|
| previous_day1 | 2023_validation | 24h | daily_mean | 246 | 31.35 / 30.24 | [-2.98, 5.07] | 80.1% |
| previous_day1 | 2024_test | 24h | daily_mean | 235 | 24.36 / 23.76 | [-5.46, 7.58] | 89.4% |
| previous_day1 | 2023_validation | 24h | night_00_05 | 246 | 46.00 / 46.50 | [-5.49, 4.58] | 80.1% |
| previous_day1 | 2024_test | 24h | night_00_05 | 235 | 33.49 / 33.82 | [-5.87, 5.89] | 87.2% |
| previous_day1 | 2023_validation | 24h | morning_06_11 | 246 | 43.57 / 42.33 | [-2.98, 5.32] | 80.1% |
| previous_day1 | 2024_test | 24h | morning_06_11 | 235 | 34.27 / 32.08 | [-3.88, 8.88] | 87.2% |
| previous_day1 | 2023_validation | 24h | afternoon_12_17 | 246 | 24.28 / 21.18 | [-0.19, 6.59] | 80.1% |
| previous_day1 | 2024_test | 24h | afternoon_12_17 | 235 | 25.30 / 21.14 | [-2.14, 11.49] | 85.1% |
| previous_day1 | 2023_validation | 24h | evening_18_23 | 246 | 33.34 / 29.55 | [-0.74, 8.66] | 80.1% |
| previous_day1 | 2024_test | 24h | evening_18_23 | 235 | 25.92 / 27.70 | [-5.89, 2.46] | 92.3% |
| previous_day1 | 2023_validation | 48h | daily_mean | 247 | 32.71 / 30.17 | [-1.90, 6.87] | 80.2% |
| previous_day1 | 2024_test | 48h | daily_mean | 234 | 27.21 / 23.84 | [-3.45, 11.19] | 94.9% |
| previous_day1 | 2023_validation | 48h | night_00_05 | 247 | 47.05 / 46.37 | [-4.01, 5.27] | 80.2% |
| previous_day1 | 2024_test | 48h | night_00_05 | 234 | 36.10 / 33.85 | [-3.43, 8.91] | 90.6% |
| previous_day1 | 2023_validation | 48h | morning_06_11 | 247 | 47.41 / 42.33 | [-0.54, 10.37] | 80.2% |
| previous_day1 | 2024_test | 48h | morning_06_11 | 234 | 36.02 / 32.10 | [-2.89, 11.79] | 90.2% |
| previous_day1 | 2023_validation | 48h | afternoon_12_17 | 247 | 23.99 / 21.21 | [0.02, 5.64] | 80.2% |
| previous_day1 | 2024_test | 48h | afternoon_12_17 | 234 | 27.75 / 21.02 | [-1.42, 16.43] | 91.9% |
| previous_day1 | 2023_validation | 48h | evening_18_23 | 247 | 34.55 / 29.50 | [0.80, 9.70] | 80.2% |
| previous_day1 | 2024_test | 48h | evening_18_23 | 234 | 28.07 / 27.77 | [-4.09, 4.98] | 93.2% |
| previous_day2 | 2023_validation | 24h | daily_mean | 246 | 31.78 / 30.24 | [-2.58, 5.63] | 80.1% |
| previous_day2 | 2024_test | 24h | daily_mean | 235 | 24.64 / 23.76 | [-5.16, 7.66] | 88.5% |
| previous_day2 | 2023_validation | 24h | night_00_05 | 246 | 46.25 / 46.50 | [-5.29, 4.77] | 80.1% |
| previous_day2 | 2024_test | 24h | night_00_05 | 235 | 34.78 / 33.82 | [-4.27, 7.00] | 87.2% |
| previous_day2 | 2023_validation | 24h | morning_06_11 | 246 | 43.35 / 42.33 | [-3.27, 4.97] | 80.1% |
| previous_day2 | 2024_test | 24h | morning_06_11 | 235 | 34.16 / 32.08 | [-4.35, 8.88] | 87.2% |
| previous_day2 | 2023_validation | 24h | afternoon_12_17 | 246 | 24.50 / 21.18 | [-0.04, 6.98] | 80.1% |
| previous_day2 | 2024_test | 24h | afternoon_12_17 | 235 | 25.24 / 21.14 | [-2.24, 11.34] | 86.0% |
| previous_day2 | 2023_validation | 24h | evening_18_23 | 246 | 33.96 / 29.55 | [-0.31, 9.52] | 80.1% |
| previous_day2 | 2024_test | 24h | evening_18_23 | 235 | 26.04 / 27.70 | [-5.62, 2.55] | 93.2% |
| previous_day2 | 2023_validation | 48h | daily_mean | 247 | 32.94 / 30.17 | [-1.84, 7.18] | 80.2% |
| previous_day2 | 2024_test | 48h | daily_mean | 234 | 27.76 / 23.84 | [-2.89, 11.85] | 95.7% |
| previous_day2 | 2023_validation | 48h | night_00_05 | 247 | 47.23 / 46.37 | [-3.69, 5.48] | 80.2% |
| previous_day2 | 2024_test | 48h | night_00_05 | 234 | 37.32 / 33.85 | [-2.16, 10.04] | 90.6% |
| previous_day2 | 2023_validation | 48h | morning_06_11 | 247 | 47.38 / 42.33 | [-0.52, 10.29] | 80.2% |
| previous_day2 | 2024_test | 48h | morning_06_11 | 234 | 36.25 / 32.10 | [-2.64, 11.97] | 90.2% |
| previous_day2 | 2023_validation | 48h | afternoon_12_17 | 247 | 24.09 / 21.21 | [0.07, 5.78] | 80.2% |
| previous_day2 | 2024_test | 48h | afternoon_12_17 | 234 | 28.11 / 21.02 | [-1.07, 16.65] | 93.2% |
| previous_day2 | 2023_validation | 48h | evening_18_23 | 247 | 34.87 / 29.50 | [0.92, 10.26] | 80.2% |
| previous_day2 | 2024_test | 48h | evening_18_23 | 234 | 27.46 / 27.77 | [-4.68, 4.22] | 93.2% |

### Standalone Previous Runs coverage by season

| Lead | Horizon | Aggregate | Season | Days | Coverage | Mean width (µg/m³) |
|---|---:|---|---|---:|---:|---:|
| previous_day1 | 24h | daily_mean | Winter | 68 | 89.7% | 175.5 |
| previous_day1 | 24h | daily_mean | Pre-Monsoon | 57 | 82.5% | 85.1 |
| previous_day1 | 24h | daily_mean | Monsoon | 93 | 94.6% | 50.2 |
| previous_day1 | 24h | daily_mean | Post-Monsoon | 17 | 82.4% | 82.5 |
| previous_day1 | 24h | night_00_05 | Winter | 68 | 91.2% | 215.6 |
| previous_day1 | 24h | night_00_05 | Pre-Monsoon | 57 | 80.7% | 115.0 |
| previous_day1 | 24h | night_00_05 | Monsoon | 93 | 91.4% | 63.7 |
| previous_day1 | 24h | night_00_05 | Post-Monsoon | 17 | 70.6% | 102.4 |
| previous_day1 | 24h | morning_06_11 | Winter | 68 | 82.4% | 207.3 |
| previous_day1 | 24h | morning_06_11 | Pre-Monsoon | 57 | 80.7% | 104.9 |
| previous_day1 | 24h | morning_06_11 | Monsoon | 93 | 95.7% | 54.2 |
| previous_day1 | 24h | morning_06_11 | Post-Monsoon | 17 | 82.4% | 85.6 |
| previous_day1 | 24h | afternoon_12_17 | Winter | 68 | 75.0% | 134.2 |
| previous_day1 | 24h | afternoon_12_17 | Pre-Monsoon | 57 | 84.2% | 65.0 |
| previous_day1 | 24h | afternoon_12_17 | Monsoon | 93 | 93.5% | 51.3 |
| previous_day1 | 24h | afternoon_12_17 | Post-Monsoon | 17 | 82.4% | 70.3 |
| previous_day1 | 24h | evening_18_23 | Winter | 68 | 91.2% | 180.4 |
| previous_day1 | 24h | evening_18_23 | Pre-Monsoon | 57 | 89.5% | 91.3 |
| previous_day1 | 24h | evening_18_23 | Monsoon | 93 | 96.8% | 66.9 |
| previous_day1 | 24h | evening_18_23 | Post-Monsoon | 17 | 82.4% | 107.5 |
| previous_day1 | 48h | daily_mean | Winter | 67 | 98.5% | 201.0 |
| previous_day1 | 48h | daily_mean | Pre-Monsoon | 57 | 87.7% | 105.5 |
| previous_day1 | 48h | daily_mean | Monsoon | 93 | 97.8% | 68.3 |
| previous_day1 | 48h | daily_mean | Post-Monsoon | 17 | 88.2% | 108.5 |
| previous_day1 | 48h | night_00_05 | Winter | 67 | 98.5% | 240.2 |
| previous_day1 | 48h | night_00_05 | Pre-Monsoon | 57 | 84.2% | 131.0 |
| previous_day1 | 48h | night_00_05 | Monsoon | 93 | 92.5% | 75.5 |
| previous_day1 | 48h | night_00_05 | Post-Monsoon | 17 | 70.6% | 126.3 |
| previous_day1 | 48h | morning_06_11 | Winter | 67 | 91.0% | 225.3 |
| previous_day1 | 48h | morning_06_11 | Pre-Monsoon | 57 | 82.5% | 118.2 |
| previous_day1 | 48h | morning_06_11 | Monsoon | 93 | 95.7% | 65.7 |
| previous_day1 | 48h | morning_06_11 | Post-Monsoon | 17 | 82.4% | 110.9 |
| previous_day1 | 48h | afternoon_12_17 | Winter | 67 | 91.0% | 155.3 |
| previous_day1 | 48h | afternoon_12_17 | Pre-Monsoon | 57 | 87.7% | 81.6 |
| previous_day1 | 48h | afternoon_12_17 | Monsoon | 93 | 96.8% | 64.0 |
| previous_day1 | 48h | afternoon_12_17 | Post-Monsoon | 17 | 82.4% | 87.4 |
| previous_day1 | 48h | evening_18_23 | Winter | 67 | 94.0% | 190.9 |
| previous_day1 | 48h | evening_18_23 | Pre-Monsoon | 57 | 89.5% | 98.8 |
| previous_day1 | 48h | evening_18_23 | Monsoon | 93 | 96.8% | 72.3 |
| previous_day1 | 48h | evening_18_23 | Post-Monsoon | 17 | 82.4% | 117.1 |
| previous_day2 | 24h | daily_mean | Winter | 68 | 88.2% | 176.6 |
| previous_day2 | 24h | daily_mean | Pre-Monsoon | 57 | 80.7% | 84.0 |
| previous_day2 | 24h | daily_mean | Monsoon | 93 | 94.6% | 51.1 |
| previous_day2 | 24h | daily_mean | Post-Monsoon | 17 | 82.4% | 83.1 |
| previous_day2 | 24h | night_00_05 | Winter | 68 | 88.2% | 219.3 |
| previous_day2 | 24h | night_00_05 | Pre-Monsoon | 57 | 82.5% | 112.4 |
| previous_day2 | 24h | night_00_05 | Monsoon | 93 | 93.5% | 65.4 |
| previous_day2 | 24h | night_00_05 | Post-Monsoon | 17 | 64.7% | 104.4 |
| previous_day2 | 24h | morning_06_11 | Winter | 68 | 82.4% | 206.6 |
| previous_day2 | 24h | morning_06_11 | Pre-Monsoon | 57 | 80.7% | 102.1 |
| previous_day2 | 24h | morning_06_11 | Monsoon | 93 | 95.7% | 53.4 |
| previous_day2 | 24h | morning_06_11 | Post-Monsoon | 17 | 82.4% | 84.4 |
| previous_day2 | 24h | afternoon_12_17 | Winter | 68 | 77.9% | 136.0 |
| previous_day2 | 24h | afternoon_12_17 | Pre-Monsoon | 57 | 84.2% | 66.5 |
| previous_day2 | 24h | afternoon_12_17 | Monsoon | 93 | 93.5% | 52.6 |
| previous_day2 | 24h | afternoon_12_17 | Post-Monsoon | 17 | 82.4% | 71.9 |
| previous_day2 | 24h | evening_18_23 | Winter | 68 | 91.2% | 181.3 |
| previous_day2 | 24h | evening_18_23 | Pre-Monsoon | 57 | 89.5% | 91.5 |
| previous_day2 | 24h | evening_18_23 | Monsoon | 93 | 97.8% | 69.3 |
| previous_day2 | 24h | evening_18_23 | Post-Monsoon | 17 | 88.2% | 108.2 |
| previous_day2 | 48h | daily_mean | Winter | 67 | 100.0% | 202.9 |
| previous_day2 | 48h | daily_mean | Pre-Monsoon | 57 | 87.7% | 105.3 |
| previous_day2 | 48h | daily_mean | Monsoon | 93 | 98.9% | 69.5 |
| previous_day2 | 48h | daily_mean | Post-Monsoon | 17 | 88.2% | 110.2 |
| previous_day2 | 48h | night_00_05 | Winter | 67 | 97.0% | 242.6 |
| previous_day2 | 48h | night_00_05 | Pre-Monsoon | 57 | 86.0% | 128.9 |
| previous_day2 | 48h | night_00_05 | Monsoon | 93 | 92.5% | 76.4 |
| previous_day2 | 48h | night_00_05 | Post-Monsoon | 17 | 70.6% | 128.8 |
| previous_day2 | 48h | morning_06_11 | Winter | 67 | 92.5% | 222.8 |
| previous_day2 | 48h | morning_06_11 | Pre-Monsoon | 57 | 82.5% | 113.8 |
| previous_day2 | 48h | morning_06_11 | Monsoon | 93 | 94.6% | 63.5 |
| previous_day2 | 48h | morning_06_11 | Post-Monsoon | 17 | 82.4% | 106.2 |
| previous_day2 | 48h | afternoon_12_17 | Winter | 67 | 94.0% | 159.5 |
| previous_day2 | 48h | afternoon_12_17 | Pre-Monsoon | 57 | 87.7% | 84.9 |
| previous_day2 | 48h | afternoon_12_17 | Monsoon | 93 | 97.8% | 66.2 |
| previous_day2 | 48h | afternoon_12_17 | Post-Monsoon | 17 | 82.4% | 91.4 |
| previous_day2 | 48h | evening_18_23 | Winter | 67 | 92.5% | 190.4 |
| previous_day2 | 48h | evening_18_23 | Pre-Monsoon | 57 | 87.7% | 97.1 |
| previous_day2 | 48h | evening_18_23 | Monsoon | 93 | 97.8% | 72.6 |
| previous_day2 | 48h | evening_18_23 | Post-Monsoon | 17 | 88.2% | 117.8 |

## Visit-time forecast/past mix

For the 24h outlook, the 24 issue rows are the current local calendar day. At 01:00, rows 02:00–23:00 (22 hours) use the day-1 forecast archive; 00:00 and 01:00 use the past/current-side archive values. At 15:00, rows 16:00–23:00 (8 hours) use day-1 forecasts; 00:00–15:00 use past/current-side values. The t−24h feature columns stay on the past-side weather inputs. Past-side values are modeled archive/reanalysis values, not station observations. The app uses the nearer 01:00 or 15:00 calibrated delta at other visit times; those additional times were not independently scored.

Deltas are recalibrated on the corresponding 2023 visit-time mix. Results below compare to the seasonal mean on identical dates; negative CI values favor the model. Model F1 CIs are weekly-block bootstrap intervals.

| Visit time | Split | Horizon | Daily mean model / seasonal MAE | Paired 95% CI ΔMAE | Model F1 ≥55.5 [95% CI] | 80% interval coverage |
|---:|---|---:|---:|---|---:|---:|
| 01:00 | 2023_validation | 24h | 30.12 / 30.24 | [-4.10, 3.67] | 0.893 [0.822, 0.944] | 80.1% |
| 01:00 | 2024_test | 24h | 19.86 / 23.76 | [-6.81, -1.14] | 0.917 [0.867, 0.959] | 88.5% |
| 01:00 | 2023_validation | 48h | 31.99 / 30.17 | [-2.40, 5.84] | 0.860 [0.780, 0.921] | 80.2% |
| 01:00 | 2024_test | 48h | 23.53 / 23.84 | [-4.15, 3.84] | 0.869 [0.789, 0.932] | 90.2% |
| 15:00 | 2023_validation | 24h | 26.87 / 30.24 | [-6.71, 0.04] | 0.875 [0.800, 0.931] | 80.1% |
| 15:00 | 2024_test | 24h | 20.13 / 23.76 | [-6.73, -0.81] | 0.909 [0.860, 0.949] | 88.5% |
| 15:00 | 2023_validation | 48h | 28.61 / 30.17 | [-4.63, 1.53] | 0.865 [0.783, 0.924] | 80.2% |
| 15:00 | 2024_test | 48h | 21.97 / 23.84 | [-4.43, 0.62] | 0.873 [0.797, 0.932] | 86.3% |

The 2024 24h daily-mean CI passes at both checked times; the 48h CI includes zero and remains low confidence. The complete report has day-part MAE/accuracy, per-season interval coverage, and 2023 calibration deltas.

## Daily-level thresholds and offline baselines

Complete-day base rates use measured Darussalam PM only. Persistence uses yesterday's complete observed daily mean, so it is an offline stand-in and not a live-app input.

| Split | Complete days | Daily mean ≥55.5 days | Base rate | Always-positive F1 | Persistence MAE | Persistence F1 |
|---|---:|---:|---:|---:|---:|---:|
| train | 1701 | 896 | 52.7% | 0.690 | 19.35 | 0.901 |
| validation_2023 | 248 | 162 | 65.3% | 0.790 | 24.52 | 0.920 |
| test_2024 | 236 | 141 | 59.7% | 0.748 | 19.53 | 0.901 |

### 2024 interval coverage by season for the visit-time forecast/past mix

Coverage targets 80%; day parts are six-hour means. October is the post-monsoon season in this app's month mapping.

| Visit | Horizon | Aggregate | Season | Days | Coverage | Mean width (µg/m³) |
|---|---:|---|---|---:|---:|---:|
| 01:00 | 24h | daily_mean | Winter | 68 | 91.2% | 151.4 |
| 01:00 | 24h | daily_mean | Pre-Monsoon | 57 | 78.9% | 75.1 |
| 01:00 | 24h | daily_mean | Monsoon | 93 | 94.6% | 42.0 |
| 01:00 | 24h | daily_mean | Post-Monsoon | 17 | 76.5% | 72.4 |
| 01:00 | 24h | night_00_05 | Winter | 68 | 92.6% | 187.4 |
| 01:00 | 24h | night_00_05 | Pre-Monsoon | 57 | 78.9% | 99.8 |
| 01:00 | 24h | night_00_05 | Monsoon | 93 | 87.1% | 51.6 |
| 01:00 | 24h | night_00_05 | Post-Monsoon | 17 | 52.9% | 86.6 |
| 01:00 | 24h | morning_06_11 | Winter | 68 | 83.8% | 189.4 |
| 01:00 | 24h | morning_06_11 | Pre-Monsoon | 57 | 80.7% | 99.4 |
| 01:00 | 24h | morning_06_11 | Monsoon | 93 | 94.6% | 51.1 |
| 01:00 | 24h | morning_06_11 | Post-Monsoon | 17 | 82.4% | 81.2 |
| 01:00 | 24h | afternoon_12_17 | Winter | 68 | 85.3% | 116.8 |
| 01:00 | 24h | afternoon_12_17 | Pre-Monsoon | 57 | 86.0% | 69.0 |
| 01:00 | 24h | afternoon_12_17 | Monsoon | 93 | 95.7% | 55.2 |
| 01:00 | 24h | afternoon_12_17 | Post-Monsoon | 17 | 82.4% | 74.2 |
| 01:00 | 24h | evening_18_23 | Winter | 68 | 92.6% | 156.9 |
| 01:00 | 24h | evening_18_23 | Pre-Monsoon | 57 | 80.7% | 77.0 |
| 01:00 | 24h | evening_18_23 | Monsoon | 93 | 94.6% | 55.0 |
| 01:00 | 24h | evening_18_23 | Post-Monsoon | 17 | 76.5% | 92.3 |
| 01:00 | 48h | daily_mean | Winter | 67 | 97.0% | 174.7 |
| 01:00 | 48h | daily_mean | Pre-Monsoon | 57 | 77.2% | 87.9 |
| 01:00 | 48h | daily_mean | Monsoon | 93 | 94.6% | 51.8 |
| 01:00 | 48h | daily_mean | Post-Monsoon | 17 | 82.4% | 89.9 |
| 01:00 | 48h | night_00_05 | Winter | 67 | 89.6% | 207.9 |
| 01:00 | 48h | night_00_05 | Pre-Monsoon | 57 | 78.9% | 110.1 |
| 01:00 | 48h | night_00_05 | Monsoon | 93 | 87.1% | 58.9 |
| 01:00 | 48h | night_00_05 | Post-Monsoon | 17 | 64.7% | 103.6 |
| 01:00 | 48h | morning_06_11 | Winter | 67 | 91.0% | 208.8 |
| 01:00 | 48h | morning_06_11 | Pre-Monsoon | 57 | 82.5% | 109.7 |
| 01:00 | 48h | morning_06_11 | Monsoon | 93 | 95.7% | 58.7 |
| 01:00 | 48h | morning_06_11 | Post-Monsoon | 17 | 82.4% | 101.6 |
| 01:00 | 48h | afternoon_12_17 | Winter | 67 | 88.1% | 133.8 |
| 01:00 | 48h | afternoon_12_17 | Pre-Monsoon | 57 | 84.2% | 71.1 |
| 01:00 | 48h | afternoon_12_17 | Monsoon | 93 | 93.5% | 55.3 |
| 01:00 | 48h | afternoon_12_17 | Post-Monsoon | 17 | 82.4% | 76.8 |
| 01:00 | 48h | evening_18_23 | Winter | 67 | 92.5% | 172.3 |
| 01:00 | 48h | evening_18_23 | Pre-Monsoon | 57 | 84.2% | 84.5 |
| 01:00 | 48h | evening_18_23 | Monsoon | 93 | 95.7% | 58.5 |
| 01:00 | 48h | evening_18_23 | Post-Monsoon | 17 | 76.5% | 101.5 |
| 15:00 | 24h | daily_mean | Winter | 68 | 94.1% | 144.6 |
| 15:00 | 24h | daily_mean | Pre-Monsoon | 57 | 77.2% | 72.6 |
| 15:00 | 24h | daily_mean | Monsoon | 93 | 93.5% | 39.5 |
| 15:00 | 24h | daily_mean | Post-Monsoon | 17 | 76.5% | 74.8 |
| 15:00 | 24h | night_00_05 | Winter | 68 | 95.6% | 186.0 |
| 15:00 | 24h | night_00_05 | Pre-Monsoon | 57 | 80.7% | 106.9 |
| 15:00 | 24h | night_00_05 | Monsoon | 93 | 87.1% | 58.9 |
| 15:00 | 24h | night_00_05 | Post-Monsoon | 17 | 64.7% | 101.3 |
| 15:00 | 24h | morning_06_11 | Winter | 68 | 83.8% | 163.6 |
| 15:00 | 24h | morning_06_11 | Pre-Monsoon | 57 | 70.2% | 85.1 |
| 15:00 | 24h | morning_06_11 | Monsoon | 93 | 86.0% | 38.2 |
| 15:00 | 24h | morning_06_11 | Post-Monsoon | 17 | 76.5% | 78.1 |
| 15:00 | 24h | afternoon_12_17 | Winter | 68 | 83.8% | 102.3 |
| 15:00 | 24h | afternoon_12_17 | Pre-Monsoon | 57 | 78.9% | 52.0 |
| 15:00 | 24h | afternoon_12_17 | Monsoon | 93 | 87.1% | 36.5 |
| 15:00 | 24h | afternoon_12_17 | Post-Monsoon | 17 | 70.6% | 58.0 |
| 15:00 | 24h | evening_18_23 | Winter | 68 | 92.6% | 156.9 |
| 15:00 | 24h | evening_18_23 | Pre-Monsoon | 57 | 80.7% | 77.0 |
| 15:00 | 24h | evening_18_23 | Monsoon | 93 | 94.6% | 55.0 |
| 15:00 | 24h | evening_18_23 | Post-Monsoon | 17 | 76.5% | 92.3 |
| 15:00 | 48h | daily_mean | Winter | 67 | 95.5% | 154.8 |
| 15:00 | 48h | daily_mean | Pre-Monsoon | 57 | 73.7% | 74.2 |
| 15:00 | 48h | daily_mean | Monsoon | 93 | 90.3% | 39.9 |
| 15:00 | 48h | daily_mean | Post-Monsoon | 17 | 70.6% | 78.0 |
| 15:00 | 48h | night_00_05 | Winter | 67 | 95.5% | 191.6 |
| 15:00 | 48h | night_00_05 | Pre-Monsoon | 57 | 73.7% | 102.5 |
| 15:00 | 48h | night_00_05 | Monsoon | 93 | 88.2% | 54.9 |
| 15:00 | 48h | night_00_05 | Post-Monsoon | 17 | 52.9% | 99.0 |
| 15:00 | 48h | morning_06_11 | Winter | 67 | 86.6% | 173.8 |
| 15:00 | 48h | morning_06_11 | Pre-Monsoon | 57 | 71.9% | 87.3 |
| 15:00 | 48h | morning_06_11 | Monsoon | 93 | 87.1% | 39.9 |
| 15:00 | 48h | morning_06_11 | Post-Monsoon | 17 | 82.4% | 82.7 |
| 15:00 | 48h | afternoon_12_17 | Winter | 67 | 88.1% | 117.2 |
| 15:00 | 48h | afternoon_12_17 | Pre-Monsoon | 57 | 82.5% | 58.4 |
| 15:00 | 48h | afternoon_12_17 | Monsoon | 93 | 91.4% | 42.2 |
| 15:00 | 48h | afternoon_12_17 | Post-Monsoon | 17 | 76.5% | 64.6 |
| 15:00 | 48h | evening_18_23 | Winter | 67 | 92.5% | 172.3 |
| 15:00 | 48h | evening_18_23 | Pre-Monsoon | 57 | 84.2% | 84.5 |
| 15:00 | 48h | evening_18_23 | Monsoon | 93 | 95.7% | 58.5 |
| 15:00 | 48h | evening_18_23 | Post-Monsoon | 17 | 76.5% | 101.5 |

The table `deployed_model_f1` in the JSON gives 2023/2024 daily F1 and weekly-block CIs for each live horizon. The full interval results target 80%; deltas use only the 2023 calibration split.

- **24h gate:** passes the 2024 daily-mean CI rule. 48h remains low confidence because its interval includes zero.
- **48h gate:** does not pass the 2024 daily-mean CI rule. 48h remains low confidence because its interval includes zero.
- **Year limitation:** The 24h gate passes on the 2024 test only. On 2023 validation, both checked visit-time mix CIs include zero; the Previous Runs archive is incomplete (temperature only), and the standalone day-1 proxy shows no improvement. Forecast skill depends on the quality of weather forecasts available to the app.

## 2024 daily-mean weather-source comparison

Each source's 80% delta is calibrated on its 2023 validation rows. Previous Runs uses the 24h day-1 proxy for the 24h model and 48h day-2 proxy for the 48h model. Forecast/past mix deltas are calibrated on the corresponding 2023 mix.

| Weather input | Horizon | Days | MAE (µg/m³) | Paired CI vs seasonal MAE | 80% coverage |
|---|---:|---:|---:|---|---:|
| Explicit ERA5 | 24h | 235 | 21.01 | [-5.96, -0.04] | 85.1% |
| Explicit ERA5 | 48h | 234 | 21.77 | [-4.75, 0.17] | 84.6% |
| Historical Forecast | 24h | 235 | 20.52 | [-6.40, -0.36] | 86.0% |
| Historical Forecast | 48h | 234 | 21.80 | [-4.33, 0.03] | 84.6% |
| Previous Runs day-1 | 24h | 235 | 24.36 | [-5.46, 7.58] | 89.4% |
| Previous Runs day-2 | 48h | 234 | 27.76 | [-2.89, 11.85] | 95.7% |
| Past / forecast mix 01:00 | 24h | 235 | 19.86 | [-6.81, -1.14] | 88.5% |
| Past / forecast mix 01:00 | 48h | 234 | 23.53 | [-4.15, 3.84] | 90.2% |
| Past / forecast mix 15:00 | 24h | 235 | 20.13 | [-6.73, -0.81] | 88.5% |
| Past / forecast mix 15:00 | 48h | 234 | 21.97 | [-4.43, 0.62] | 86.3% |

Standalone day-1 is used for the 24h table row and day-2 for 48h; each lead's series supplies every issue-time weather feature and its 24h lag. In the 2023 calibration period, the saved Previous Runs series contains temperature only, so humidity, wind, precipitation and pressure are missing across both current and lag rows. This creates missing inputs and the paired CI includes zero.

At 01:00, only issue rows 02-23 use previous_day1; at 15:00, only issue rows 16-23 do. Other issue rows and every t-24h lag use the training Archive API default Best Match historical series (past-side). On 2023 calibration rows, the forecast subset has temperature only and other forecast variables are NaN; the calibration deltas are calibrated on this exact mixed source in 2023, not imported from 2024.

At a 01:00 visit, app forecast values for future issue hours 02-23 have weather lead times 1-22h; at 15:00, issue hours 16-23 have lead times 1-8h. These differ from Previous Runs day-1/day-2 proxies, whose valid weather was forecast about 24/48h ahead. The app's 48h day-after-tomorrow forecast hours have 1-22h or 1-8h weather leads at the tested visits as well; target horizon does not change weather API lead time for a given issue hour.

## October reliability note

October has no demonstrated skill. The 2024 24h hourly 80% interval covered 66.8% of target hours; this is an hourly statistic, not a daily-day count. On the Historical Forecast 24h daily aggregate, 13 of 17 October days were covered (76.5%). In the 2026 Smart Air monitor comparison, the 24h model-minus-seasonal MAE was +1.05 µg/m³ for 2 monitors and 31 days (point estimate, not a CI). The Forecast page marks October target dates as unreliable.
The October daily coverage comes from the 01:00 mix post-monsoon subgroup: n=17 days, 76.5% covered. Post-monsoon is October only in this month mapping.

For the separate Historical Forecast stability analysis by year, season, and quarter, see `reports/daily_outlook_backtest.md`.
