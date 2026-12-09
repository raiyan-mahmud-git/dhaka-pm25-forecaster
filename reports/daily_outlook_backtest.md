# Daily PM₂.₅ Outlook Backtest

> **Source correction (2026-12-09):** The training weather cache is not explicit ERA5. Its Archive API request omitted `models=era5`, so it used default Best Match. The old exact feature parity with Historical Forecast therefore compared two Best Match series; its model scores remain valid for that archive cache but do not establish ERA5-versus-forecast equivalence or as-issued forecast performance. The follow-up Previous Runs source audit, visit-time mixed-source backtest, and operational gate are in [`operational_daily_weather_validation.md`](operational_daily_weather_validation.md). Use that report for the current outlook decision.

The deployed hourly weather/calendar-only LightGBM models were applied once per target hour at issue time `target − horizon`. Daily means and four six-hour day parts are averages of those hourly model predictions, paired with the measured hourly Darussalam targets and train-period month/hour seasonal means on identical complete days.

Day parts use Asia/Dhaka hour-ending timestamps: night 00–05, morning 06–11, afternoon 12–17, evening 18–23. EPA categories use the shared 2024 breakpoint helper. F1 is reported for daily mean ≥55.5 µg/m³. Weekly-block confidence intervals are paired CIs for live-model MAE minus seasonal-baseline MAE. Each aggregate's 80% conformal delta was calibrated on 2023 validation aggregates using averaged hourly quantile bounds; the same delta is used on 2024 test days.

## Results

Metrics are shown as live / seasonal-mean baseline; a negative paired difference favors the model.

### ERA5

| Split | Horizon | Aggregate | Days | MAE model / baseline | Exact cat % model / baseline | Within-1 cat % model / baseline | F1 ≥55.5 daily model / baseline | Paired CI ΔMAE | 80% interval delta | Coverage |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| 2023 val | 24h | daily_mean | 246 | 25.15 / 30.24 | 63.0 / 56.5 | 95.9 / 90.7 | 0.872 / 0.858 | [-8.44, -1.96] | 0.41 µg/m³ | 80.1% |
| 2024 test | 24h | daily_mean | 235 | 20.52 / 23.76 | 62.6 / 53.6 | 98.3 / 97.0 | 0.895 / 0.871 | [-6.40, -0.36] | 0.41 µg/m³ | 86.0% |
| 2023 val | 24h | night_00_05 | 246 | 41.23 / 46.50 | 49.2 / 41.1 | 94.3 / 87.8 | — / — | [-9.27, -1.46] | 9.27 µg/m³ | 80.1% |
| 2024 test | 24h | night_00_05 | 235 | 29.49 / 33.82 | 57.9 / 49.8 | 95.3 / 91.9 | — / — | [-7.52, -1.34] | 9.27 µg/m³ | 86.4% |
| 2023 val | 24h | morning_06_11 | 246 | 35.92 / 42.33 | 52.8 / 44.7 | 97.2 / 91.9 | — / — | [-10.61, -2.74] | 0.00 µg/m³ | 80.1% |
| 2024 test | 24h | morning_06_11 | 235 | 28.57 / 32.08 | 53.2 / 50.2 | 95.3 / 93.2 | — / — | [-7.32, -0.19] | 0.00 µg/m³ | 80.9% |
| 2023 val | 24h | afternoon_12_17 | 246 | 19.97 / 21.18 | 63.4 / 58.1 | 95.1 / 93.1 | — / — | [-3.22, 0.74] | 1.81 µg/m³ | 80.1% |
| 2024 test | 24h | afternoon_12_17 | 235 | 20.59 / 21.14 | 51.5 / 46.4 | 97.0 / 95.3 | — / — | [-2.70, 2.10] | 1.81 µg/m³ | 80.4% |
| 2023 val | 24h | evening_18_23 | 246 | 26.41 / 29.55 | 61.8 / 54.9 | 95.5 / 91.9 | — / — | [-6.48, -0.07] | 2.58 µg/m³ | 80.1% |
| 2024 test | 24h | evening_18_23 | 235 | 24.06 / 27.70 | 58.7 / 49.8 | 96.2 / 94.9 | — / — | [-6.56, -0.98] | 2.58 µg/m³ | 83.0% |
| 2023 val | 48h | daily_mean | 247 | 26.76 / 30.17 | 57.9 / 56.7 | 94.3 / 90.7 | 0.869 / 0.859 | [-6.11, -0.89] | 0.00 µg/m³ | 80.6% |
| 2024 test | 48h | daily_mean | 234 | 21.80 / 23.84 | 58.1 / 53.4 | 97.9 / 97.0 | 0.864 / 0.870 | [-4.33, 0.03] | 0.00 µg/m³ | 84.6% |
| 2023 val | 48h | night_00_05 | 247 | 42.37 / 46.37 | 47.8 / 41.3 | 92.7 / 87.9 | — / — | [-7.41, -0.78] | 7.28 µg/m³ | 80.2% |
| 2024 test | 48h | night_00_05 | 234 | 31.91 / 33.85 | 53.0 / 49.6 | 94.0 / 91.9 | — / — | [-4.41, 0.32] | 7.28 µg/m³ | 84.2% |
| 2023 val | 48h | morning_06_11 | 247 | 37.59 / 42.33 | 50.6 / 44.9 | 94.7 / 91.9 | — / — | [-8.23, -1.80] | 0.78 µg/m³ | 80.2% |
| 2024 test | 48h | morning_06_11 | 234 | 29.49 / 32.10 | 49.1 / 50.0 | 95.7 / 93.2 | — / — | [-5.30, -0.18] | 0.78 µg/m³ | 82.9% |
| 2023 val | 48h | afternoon_12_17 | 247 | 20.86 / 21.21 | 59.5 / 57.9 | 93.1 / 93.1 | — / — | [-2.10, 1.31] | 2.68 µg/m³ | 80.2% |
| 2024 test | 48h | afternoon_12_17 | 234 | 20.42 / 21.02 | 49.6 / 46.2 | 96.2 / 95.3 | — / — | [-2.08, 1.04] | 2.68 µg/m³ | 83.8% |
| 2023 val | 48h | evening_18_23 | 247 | 28.41 / 29.50 | 57.1 / 55.1 | 95.5 / 91.9 | — / — | [-4.14, 1.62] | 1.29 µg/m³ | 80.2% |
| 2024 test | 48h | evening_18_23 | 234 | 25.37 / 27.77 | 50.9 / 49.6 | 96.2 / 94.9 | — / — | [-4.93, -0.05] | 1.29 µg/m³ | 80.3% |

#### 2024 80% interval coverage by season

| Horizon | Aggregate | Delta (µg/m³) | Winter | Pre-monsoon | Monsoon | Post-monsoon |
|---:|---|---:|---:|---:|---:|---:|
| 24h | daily_mean | 0.41 | 92.6% | 75.4% | 89.2% | 76.5% |
| 24h | night_00_05 | 9.27 | 95.6% | 80.7% | 87.1% | 64.7% |
| 24h | morning_06_11 | 0.00 | 83.8% | 70.2% | 86.0% | 76.5% |
| 24h | afternoon_12_17 | 1.81 | 82.4% | 77.2% | 82.8% | 70.6% |
| 24h | evening_18_23 | 2.58 | 88.2% | 73.7% | 87.1% | 70.6% |
| 48h | daily_mean | 0.00 | 95.5% | 73.7% | 86.0% | 70.6% |
| 48h | night_00_05 | 7.28 | 95.5% | 73.7% | 88.2% | 52.9% |
| 48h | morning_06_11 | 0.78 | 86.6% | 71.9% | 87.1% | 82.4% |
| 48h | afternoon_12_17 | 2.68 | 88.1% | 75.4% | 88.2% | 70.6% |
| 48h | evening_18_23 | 1.29 | 83.6% | 68.4% | 88.2% | 64.7% |

### Open-Meteo Historical Forecast

| Split | Horizon | Aggregate | Days | MAE model / baseline | Exact cat % model / baseline | Within-1 cat % model / baseline | F1 ≥55.5 daily model / baseline | Paired CI ΔMAE | 80% interval delta | Coverage |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| 2023 val | 24h | daily_mean | 246 | 25.15 / 30.24 | 63.0 / 56.5 | 95.9 / 90.7 | 0.872 / 0.858 | [-8.44, -1.96] | 0.41 µg/m³ | 80.1% |
| 2024 test | 24h | daily_mean | 235 | 20.52 / 23.76 | 62.6 / 53.6 | 98.3 / 97.0 | 0.895 / 0.871 | [-6.40, -0.36] | 0.41 µg/m³ | 86.0% |
| 2023 val | 24h | night_00_05 | 246 | 41.23 / 46.50 | 49.2 / 41.1 | 94.3 / 87.8 | — / — | [-9.27, -1.46] | 9.27 µg/m³ | 80.1% |
| 2024 test | 24h | night_00_05 | 235 | 29.49 / 33.82 | 57.9 / 49.8 | 95.3 / 91.9 | — / — | [-7.52, -1.34] | 9.27 µg/m³ | 86.4% |
| 2023 val | 24h | morning_06_11 | 246 | 35.92 / 42.33 | 52.8 / 44.7 | 97.2 / 91.9 | — / — | [-10.61, -2.74] | 0.00 µg/m³ | 80.1% |
| 2024 test | 24h | morning_06_11 | 235 | 28.57 / 32.08 | 53.2 / 50.2 | 95.3 / 93.2 | — / — | [-7.32, -0.19] | 0.00 µg/m³ | 80.9% |
| 2023 val | 24h | afternoon_12_17 | 246 | 19.97 / 21.18 | 63.4 / 58.1 | 95.1 / 93.1 | — / — | [-3.22, 0.74] | 1.81 µg/m³ | 80.1% |
| 2024 test | 24h | afternoon_12_17 | 235 | 20.59 / 21.14 | 51.5 / 46.4 | 97.0 / 95.3 | — / — | [-2.70, 2.10] | 1.81 µg/m³ | 80.4% |
| 2023 val | 24h | evening_18_23 | 246 | 26.41 / 29.55 | 61.8 / 54.9 | 95.5 / 91.9 | — / — | [-6.48, -0.07] | 2.58 µg/m³ | 80.1% |
| 2024 test | 24h | evening_18_23 | 235 | 24.06 / 27.70 | 58.7 / 49.8 | 96.2 / 94.9 | — / — | [-6.56, -0.98] | 2.58 µg/m³ | 83.0% |
| 2023 val | 48h | daily_mean | 247 | 26.76 / 30.17 | 57.9 / 56.7 | 94.3 / 90.7 | 0.869 / 0.859 | [-6.11, -0.89] | 0.00 µg/m³ | 80.6% |
| 2024 test | 48h | daily_mean | 234 | 21.80 / 23.84 | 58.1 / 53.4 | 97.9 / 97.0 | 0.864 / 0.870 | [-4.33, 0.03] | 0.00 µg/m³ | 84.6% |
| 2023 val | 48h | night_00_05 | 247 | 42.37 / 46.37 | 47.8 / 41.3 | 92.7 / 87.9 | — / — | [-7.41, -0.78] | 7.28 µg/m³ | 80.2% |
| 2024 test | 48h | night_00_05 | 234 | 31.91 / 33.85 | 53.0 / 49.6 | 94.0 / 91.9 | — / — | [-4.41, 0.32] | 7.28 µg/m³ | 84.2% |
| 2023 val | 48h | morning_06_11 | 247 | 37.59 / 42.33 | 50.6 / 44.9 | 94.7 / 91.9 | — / — | [-8.23, -1.80] | 0.78 µg/m³ | 80.2% |
| 2024 test | 48h | morning_06_11 | 234 | 29.49 / 32.10 | 49.1 / 50.0 | 95.7 / 93.2 | — / — | [-5.30, -0.18] | 0.78 µg/m³ | 82.9% |
| 2023 val | 48h | afternoon_12_17 | 247 | 20.86 / 21.21 | 59.5 / 57.9 | 93.1 / 93.1 | — / — | [-2.10, 1.31] | 2.68 µg/m³ | 80.2% |
| 2024 test | 48h | afternoon_12_17 | 234 | 20.42 / 21.02 | 49.6 / 46.2 | 96.2 / 95.3 | — / — | [-2.08, 1.04] | 2.68 µg/m³ | 83.8% |
| 2023 val | 48h | evening_18_23 | 247 | 28.41 / 29.50 | 57.1 / 55.1 | 95.5 / 91.9 | — / — | [-4.14, 1.62] | 1.29 µg/m³ | 80.2% |
| 2024 test | 48h | evening_18_23 | 234 | 25.37 / 27.77 | 50.9 / 49.6 | 96.2 / 94.9 | — / — | [-4.93, -0.05] | 1.29 µg/m³ | 80.3% |

#### 2024 80% interval coverage by season

| Horizon | Aggregate | Delta (µg/m³) | Winter | Pre-monsoon | Monsoon | Post-monsoon |
|---:|---|---:|---:|---:|---:|---:|
| 24h | daily_mean | 0.41 | 92.6% | 75.4% | 89.2% | 76.5% |
| 24h | night_00_05 | 9.27 | 95.6% | 80.7% | 87.1% | 64.7% |
| 24h | morning_06_11 | 0.00 | 83.8% | 70.2% | 86.0% | 76.5% |
| 24h | afternoon_12_17 | 1.81 | 82.4% | 77.2% | 82.8% | 70.6% |
| 24h | evening_18_23 | 2.58 | 88.2% | 73.7% | 87.1% | 70.6% |
| 48h | daily_mean | 0.00 | 95.5% | 73.7% | 86.0% | 70.6% |
| 48h | night_00_05 | 7.28 | 95.5% | 73.7% | 88.2% | 52.9% |
| 48h | morning_06_11 | 0.78 | 86.6% | 71.9% | 87.1% | 82.4% |
| 48h | afternoon_12_17 | 2.68 | 88.1% | 75.4% | 88.2% | 70.6% |
| 48h | evening_18_23 | 1.29 | 83.6% | 68.4% | 88.2% | 64.7% |

## Operational weather feature parity

| Split | Issue rows | Comparable feature values | Maximum absolute difference vs ERA5 |
|---|---:|---:|---:|
| 2023 validation | 8712 | 165528 | 0 |
| 2024 test | 8784 | 166896 | 0 |

## Adoption gate

- **24h: passes** the daily-mean gate. 2024 paired 95% CI for daily MAE difference: [-6.40, -0.36] µg/m³. The full paired 95% CI is below zero.
- **48h: does not pass** the daily-mean gate. 2024 paired 95% CI for daily MAE difference: [-4.33, 0.03] µg/m³. The paired 95% CI includes zero or favors the seasonal mean; keep this horizon low confidence.

Only the daily-mean gate controls adoption; day-part metrics are diagnostics. Historical Forecast weather is the operational-weather stand-in. Its feature parity against ERA5 is recorded in the JSON. This is still a hindcast, not measured 2025–2026 verification.
