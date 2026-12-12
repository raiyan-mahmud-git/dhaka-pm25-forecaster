# Daily PM₂.₅ Outlook Backtest

The deployed hourly weather/calendar-only LightGBM models were applied once per target hour at issue time `target − horizon`. Daily means and four six-hour day parts are averages of those hourly model predictions, paired with the measured hourly Darussalam targets and train-period month/hour seasonal means on identical complete days.

Day parts use Asia/Dhaka hour-ending timestamps: night 00–05, morning 06–11, afternoon 12–17, evening 18–23. EPA categories use the shared 2024 breakpoint helper. F1 is reported for daily mean ≥55.5 µg/m³. Weekly-block confidence intervals are paired CIs for live-model MAE minus seasonal-baseline MAE. Each aggregate's 80% conformal delta was calibrated on 2023 validation aggregates using averaged hourly quantile bounds; the same delta is used on 2024 test days.

## Results

Metrics are shown as live / seasonal-mean baseline; a negative paired difference favors the model.

### Open-Meteo Archive default Best Match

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

## Historical Forecast stability check · 24h daily mean

The Historical Forecast series is available in both validation and test years. Rows below are recomputed from the 24 hourly predictions per complete day using the stored live model, the train-fitted month/hour baseline, and the paired weekly-block bootstrap (2,000 draws, seed 42). Negative differences favor the model. Quarter and season subsets are small; their intervals are descriptive.

| Year | Period | Complete days | Model MAE | Seasonal MAE | ΔMAE | Paired 95% CI |
|---:|---|---:|---:|---:|---:|---|
| 2023 | Overall | 246 | 25.15 | 30.24 | -5.09 | [-8.44, -1.96] |
| 2023 | Winter | 67 | 40.04 | 46.28 | -6.24 | [-15.44, +2.88] |
| 2023 | Pre-Monsoon | 65 | 28.44 | 36.96 | -8.52 | [-13.87, -3.36] |
| 2023 | Monsoon | 91 | 13.44 | 14.48 | -1.04 | [-2.23, +0.03] |
| 2023 | Post-Monsoon | 23 | 18.83 | 26.92 | -8.09 | [-19.76, -2.02] |
| 2023 | Q1 | 68 | 43.79 | 49.11 | -5.32 | [-12.84, +2.74] |
| 2023 | Q2 | 54 | 24.45 | 28.46 | -4.01 | [-7.21, -0.66] |
| 2023 | Q3 | 76 | 11.35 | 12.19 | -0.83 | [-2.05, +0.30] |
| 2023 | Q4 | 48 | 21.38 | 34.11 | -12.72 | [-22.87, -4.27] |
| 2024 | Overall | 235 | 20.52 | 23.76 | -3.24 | [-6.40, -0.36] |
| 2024 | Winter | 68 | 29.41 | 35.98 | -6.57 | [-15.30, +1.66] |
| 2024 | Pre-Monsoon | 57 | 22.74 | 26.51 | -3.76 | [-10.13, +2.47] |
| 2024 | Monsoon | 93 | 11.06 | 11.64 | -0.58 | [-1.32, +0.23] |
| 2024 | Post-Monsoon | 17 | 29.26 | 31.94 | -2.68 | [-9.48, +2.43] |
| 2024 | Q1 | 45 | 29.41 | 30.24 | -0.82 | [-13.05, +7.91] |
| 2024 | Q2 | 66 | 19.32 | 22.95 | -3.63 | [-9.18, +1.43] |
| 2024 | Q3 | 72 | 10.92 | 11.77 | -0.85 | [-1.65, +0.11] |
| 2024 | Q4 | 52 | 27.64 | 35.78 | -8.14 | [-14.68, -2.09] |

On this complete Historical Forecast source, the 24h model beats the seasonal mean overall in both years; the point gain is smaller in 2024 (−3.24 vs −5.09 µg/m³), but both overall CIs are below zero. Thus 2024 is weaker, not an obvious overall outlier by this check. Most season and quarter CIs include zero, so subgroup results are uncertain. This does not override the separate 2023 visit-time mix result: its checked 01:00 and 15:00 CIs include zero because those forecast/past mixes rely on incomplete Previous Runs fields.

## Operational weather feature parity

| Split | Issue rows | Comparable feature values | Maximum absolute difference vs Archive Best Match training rows |
|---|---:|---:|---:|
| 2023 validation | 8712 | 165528 | 0 |
| 2024 test | 8784 | 166896 | 0 |

## Adoption gate

- **24h: passes** the daily-mean gate. 2024 paired 95% CI for daily MAE difference: [-6.40, -0.36] µg/m³. The full paired 95% CI is below zero.
- **48h: does not pass** the daily-mean gate. 2024 paired 95% CI for daily MAE difference: [-4.33, 0.03] µg/m³. The paired 95% CI includes zero or favors the seasonal mean; keep this horizon low confidence.

Only the daily-mean gate controls adoption; day-part metrics are diagnostics. Historical Forecast weather is the operational-weather stand-in. Its feature parity against Archive Best Match training rows is recorded in the JSON. This is still a hindcast, not measured 2025–2026 verification.
