# Live source decision and weather-only outlook assessment

Updated 2026-12-08. Deployed live features are weather and calendar only. Optional CAMS PM2.5 is display-only. The app provides an expected range, not a health verdict.

> **Follow-up correction (2026-12-09):** The training weather cache described below as ERA5 was fetched from Open-Meteo Archive API without `models=era5`; its data are default Best Match. The prior zero-difference comparison to Historical Forecast was therefore a comparison of duplicate Best Match caches, not an independent operational-weather validation. The current source provenance, Previous Runs scoring, forecast/past mix, and daily-level baselines are in [`operational_daily_weather_validation.md`](operational_daily_weather_validation.md). That report controls the current daily-outlook gate and calibration.

## Decision rule and deployment

A horizon passes only if the paired weekly-block 95% CI for live-minus-baseline MAE is entirely below zero. Rows are identical within each horizon: 6,401 at 24h and 6,095 at 48h.

| Horizon | Live MAE | Best live-available baseline | Baseline MAE | Paired 95% CI | Gate |
|---|---:|---|---:|---:|---|
| 24h | 34.87 | damped_seasonal_plus_cams_anomaly | 37.08 | [-4.05, -0.48] | Pass |
| 48h | 35.98 | seasonal_mean_month_hour | 37.36 | [-3.22, +0.14] | Low confidence |

24h passes; 48h is low confidence because its paired CI includes zero. The 48h display says there is no demonstrated improvement over the seasonal average.

The final re-fit weather/calendar-only models were compared with the preserved full models on identical validation and 2024 test rows. Each paired CI includes zero on both splits, so the models remain tied within paired noise. The final models were refit on all rows available to their reduced feature set. Weather/calendar-only is deployed because it has fewer fragile input dependencies; the PM feature selection remains modular for a future measured PM source. The full models are retained for comparison as `live_full_24h.joblib` and `live_full_48h.joblib`.

## Ablation tie evidence

| Horizon | Split | Full MAE | Weather/calendar-only MAE | Paired CI (weather/calendar − full) | n |
|---|---|---:|---:|---:|---:|
| 24h | 2023 validation | 39.40 | 39.17 | [-1.38, +0.92] | 8,114 |
| 24h | 2024 test | 34.52 | 34.87 | [-0.58, +1.26] | 6,401 |
| 48h | 2023 validation | 40.91 | 40.63 | [-1.33, +0.72] | 8,123 |
| 48h | 2024 test | 36.23 | 35.98 | [-1.09, +0.66] | 6,095 |

Validation differences are small, and every paired weekly-block CI includes zero. The final artifacts are the 19 weather/calendar features plus separate full-model backups for comparison. The training feature selector can include all PM features if a measured PM feed is later available.

## 2024 identical-row scores

MAE is in µg/m³. Within-one-category means EPA-category distance ≤1; exact category is exact match; F1 uses PM2.5 ≥55.5. Station-input comparisons are references only because they require measured PM at issue time.

| Horizon | Model or baseline | n | MAE | Within 1 category | Exact category | F1 ≥55.5 |
|---|---|---:|---:|---:|---:|---:|
| 24h | Seasonal mean (month/hour) | 6,401 | 37.26 | 91.6% | 46.3% | 0.804 |
| 24h | Damped seasonal + CAMS anomaly (live-available) | 6,401 | 37.08 | 91.6% | 46.5% | 0.806 |
| 24h | CAMS persistence (live-available) | 6,401 | 55.42 | 73.0% | 28.1% | 0.682 |
| 24h | Original damped station anomaly (reference) | 6,401 | 34.82 | 92.8% | 51.5% | 0.855 |
| 24h | Station-input Set A (reference) | 6,401 | 32.72 | 94.2% | 54.5% | 0.861 |
| 24h | Deployed weather/calendar-only model | 6,401 | 34.87 | 92.5% | 50.4% | 0.838 |

### 24h target-hour CAMS PM proxy

Optimistic target-hour hindcast proxy; it uses CAMS PM at t+h and is unavailable at the forecast issue time. Open-Meteo CAMS Global is used where available, with Mendeley Dhaka-district CAMS filling the final target hours beyond the Open-Meteo cache. This is not a comparison with CAMS operational forecast output; a true forecast is expected to be less accurate than this target-valid-time proxy.
- Raw: MAE 54.58; within-one 74.9%; exact 28.6%; F1 0.703. Live-minus-proxy weekly-block CI: [-26.01, -13.75].
- Corrected: MAE 44.30; within-one 88.6%; exact 36.6%; F1 0.838. Live-minus-proxy weekly-block CI: [-14.57, -4.71].
- Train-only correction (2015–2022): Darussalam = 41.123 + 0.7298 × CAMS.
| 48h | Seasonal mean (month/hour) | 6,095 | 37.36 | 91.3% | 45.7% | 0.797 |
| 48h | Damped seasonal + CAMS anomaly (live-available) | 6,095 | 37.41 | 91.4% | 45.6% | 0.797 |
| 48h | CAMS persistence (live-available) | 6,095 | 56.98 | 70.2% | 28.5% | 0.658 |
| 48h | Original damped station anomaly (reference) | 6,095 | 36.66 | 91.8% | 48.5% | 0.833 |
| 48h | Station-input Set A (reference) | 6,095 | 34.81 | 92.7% | 51.1% | 0.841 |
| 48h | Deployed weather/calendar-only model | 6,095 | 35.98 | 91.8% | 48.7% | 0.818 |

### 48h target-hour CAMS PM proxy

Optimistic target-hour hindcast proxy; it uses CAMS PM at t+h and is unavailable at the forecast issue time. Open-Meteo CAMS Global is used where available, with Mendeley Dhaka-district CAMS filling the final target hours beyond the Open-Meteo cache. This is not a comparison with CAMS operational forecast output; a true forecast is expected to be less accurate than this target-valid-time proxy.
- Raw: MAE 53.66; within-one 75.7%; exact 29.2%; F1 0.713. Live-minus-proxy weekly-block CI: [-24.18, -11.65].
- Corrected: MAE 43.75; within-one 88.6%; exact 36.8%; F1 0.837. Live-minus-proxy weekly-block CI: [-13.15, -2.56].
- Train-only correction (2015–2022): Darussalam = 41.123 + 0.7298 × CAMS.

This is an optimistic target-hour hindcast stand-in for ‘why not just read CAMS?’ It uses CAMS PM at t+h, which is unavailable at issue time t. Open-Meteo CAMS Global is used where available; Mendeley Dhaka-district CAMS fills the final target timestamps beyond that cache. This does not compare against CAMS operational forecast output. A real forecast available at issue time is expected to be less accurate than this future-valid-time proxy.

## Inputs, alignment, and limits

The full-model ablation trained on Mendeley Dhaka-district CAMS PM for 2015–2022, selected settings on Open-Meteo CAMS Global for 2023, and tested on Open-Meteo for 2024. Deployed weather/calendar models do not consume either PM series. Training weather is Open-Meteo Archive API default Best Match; live weather is from the Open-Meteo forecast API. The `era5_*` feature names are legacy names retained for saved-model compatibility. Targets are measured Darussalam PM2.5.

The PM-input ablation selected a +2-hour alignment (source t−2h to issue time t). Weather/calendar-only deployment has no PM alignment. The CAMS data sources lack per-row initialization and lead metadata, so exact run-cycle/lead cannot be identified; CAMS Global runs twice daily at 00/12 UTC, with a five-day horizon, and Open-Meteo interpolates native 3-hour values to hourly. Historical valid-time data do not expose archived run vintages, so the backtest is not a strict as-issued replay.

There is no measured check for 2025–2026. If model weather is unavailable or over two hours old, the app shows a labeled seasonal baseline. CAMS PM API failure does not block the outlook. Since PM is not a model feature, CAMS PM freshness has no effect on predictions; only model-weather age controls the two-hour fallback.

## Parity fixture and attribution

`tests/fixtures/parity_cases.json` is 658,923 bytes (20 cases). Expected feature values are read from `data/processed/darussalam_features.parquet`, the training pipeline output; they are not generated by the app path under test. The saved inputs and predictions are serialized for app-path parity. Attribution: Ansari and Rafi, CAMS-BD, Mendeley DOI 10.17632/hwmzyh5w4w.1, CC BY 4.0; matching weather uses Open-Meteo Archive default Best Match and applicable Open-Meteo terms. The fixture is checked in, so the parity test is not skipped.

The forecast page says ‘Expected range for tomorrow’ and ‘Expected range for 48 hours ahead’, shows a Likely range (about 80%), gives no safe/unsafe verdict, and says it does not use today’s measured readings. Any optional current CAMS PM is labeled ‘Modeled estimate, may differ from what you see’ and is not a model feature. The About page retains Open-Meteo, CAMS, and CC BY 4.0 attribution.


## Interval calibration correction (2026-12-08)

The deployed app now labels its displayed range exactly **Likely range (about 80%)**. Previously the app called the result “10–90%” while using deltas selected at the 90th percentile of CQR nonconformity, so the displayed calibration target and label did not agree. We retained the 90% calibration as a documented comparison and selected the narrower 80% target. Widths are average / median in µg/m³; category span is the median count of EPA PM₂.₅ categories touched by the lower-to-upper range. Seasonal order: Winter / Pre-Monsoon / Monsoon / Post-Monsoon.

| Horizon | Target | Delta | 2023 width mean / median; median categories | 2024 width mean / median; median categories | 2023 seasonal coverage | 2024 seasonal coverage |
|---|---:|---:|---|---|---|---|
| 24h | 80% | 8.93 | 105.52 / 87.00; 3 | 101.20 / 78.40; 3 | 77.0 / 77.3 / 83.6 / 85.3% | 79.0 / 79.8 / 89.5 / 66.8% |
| 24h | 90% | 31.09 | 144.10 / 127.78; 4 | 139.08 / 119.28; 4 | 86.3 / 88.5 / 93.4 / 95.1% | 88.7 / 90.9 / 96.3 / 79.4% |
| 48h | 80% | 8.89 | 108.84 / 88.99; 3 | 103.54 / 78.60; 3 | 77.6 / 78.4 / 82.0 / 86.0% | 79.3 / 77.6 / 89.5 / 68.9% |
| 48h | 90% | 32.48 | 149.34 / 131.41; 4 | 143.00 / 119.47; 4 | 86.6 / 88.3 / 93.4 / 94.8% | 88.9 / 89.5 / 96.4 / 82.6% |

The 80% calibration is deployed. Post-monsoon means October only under `get_season_name` (months 11, 12, 1, 2 are Winter; 3–5 Pre-Monsoon; 6–9 Monsoon; the remaining month, October, is Post-Monsoon). Its 2024 coverage is below 70% at both horizons, so the forecast and About pages flag this when an October target is shown.

2024 month-by-month coverage for the chosen 80% calibration (n differs by horizon):

| Month | 24h n / coverage | 48h n / coverage |
|---|---:|---:|
| January | 647 / 78.4% | 623 / 79.5% |
| February | 546 / 78.4% | 545 / 81.3% |
| March | 362 / 84.0% | 313 / 86.6% |
| April | 439 / 79.0% | 431 / 71.2% |
| May | 677 / 78.0% | 653 / 77.5% |
| June | 541 / 89.3% | 517 / 88.6% |
| July | 744 / 92.1% | 744 / 93.0% |
| August | 644 / 90.1% | 620 / 88.4% |
| September | 441 / 84.8% | 425 / 86.1% |
| October | 398 / 66.8% | 334 / 68.9% |
| November | 609 / 79.8% | 609 / 78.7% |
| December | 353 / 79.9% | 281 / 76.2% |

The apparent October drop is consistent with a larger 2024 target and stronger model underprediction, not a demonstrated single cause. October mean Darussalam PM₂.₅ rose 78.0→100.8 µg/m³ (n=708→398); 24h point MAE rose 26.3→46.6 µg/m³ and prediction bias changed −13.3→−36.3 µg/m³. At 48h, October point MAE rose 28.4→46.9 and bias changed −13.4→−33.8 (n=708→334). Subgroup sizes also differ. The 90% calibration's October coverage was 79.4% (24h) and 82.6% (48h), showing the distribution shift remains even with broader ranges.

## Feature and fixture checks

The `is_weekend` feature currently uses Monday-based `dayofweek >= 4`, so it flags Friday, Saturday, and Sunday. Bangladesh weekend is Friday–Saturday; Sunday is misclassified. Per the no-retrain constraint, the trained encoding is unchanged. `tests/fixtures/parity_cases.json` has 20 cases: expected features and expected predictions are serialized from the training pipeline's `darussalam_features.parquet`; app feature-building and inference are the path under test. Cases include 10 winter and 10 monsoon timestamps, including three historical missingness/gap edge cases. The file is 658,923 bytes (<1 MB), attributed to CAMS-BD Darussalam, CC BY 4.0, and Open-Meteo Archive default Best Match terms. It is checked in, so this test does not need local `data/` and is not skipped in a fresh clone.

`tests/fixtures/openmeteo_live_parity_2024.json` contains 20 recorded Open-Meteo Air Quality snapshots and weather responses (270,077 bytes, <1 MB). The weather payloads were refreshed from `https://historical-forecast-api.open-meteo.com/v1/forecast`; the test parses them through the app path and compares the 19 live feature values with training-pipeline parquet rows. The prior fixture metadata described the weather as ERA5, but did not preserve original request URLs; its weather likely came from Open-Meteo Historical Weather / Archive API, and its CAMS PM snapshots are labelled as Air Quality API data. Exact original URLs for those old snapshots cannot be recovered from the file. The updated fixture records the Historical Forecast endpoint explicitly. Its 20 expected feature rows match the training parquet exactly (1e-8 tolerance), so the test uses no extra source-difference allowance for these observed cases. Attribution is recorded in the fixture. The live-path test runs without `data/` and is not skipped.


## Operational-weather validation (2023–2024)

The app requests `https://api.open-meteo.com/v1/forecast` with `past_days=2`. Open-Meteo documents that endpoint's recent past as archived forecast values and provides the Historical Forecast API as the archived forecast product, with the same forecast response/parameters and coverage from around 2022. I queried `https://historical-forecast-api.open-meteo.com/v1/forecast` at the app's configured coordinates (23.78, 90.35), six hourly weather variables, Asia/Dhaka timezone, and m/s wind. It returned hourly rows for all of 2023 and 2024 (8,760 and 8,784 raw hours). I included 2022-12-29–31 warm-up data for the `t−24h` features.

The app's `parse_openmeteo_payload` was used, including its +1-hour shift from API clock-hour values onto the project's hour-ending index. Models received weather at issue-time row `t` and `t−24h`, plus the same calendar features; the model and conformal deltas were not retrained or recalibrated. The exact same target rows were used as the Archive Best Match comparison: 8,114 / 8,123 validation rows in 2023 and 6,401 / 6,095 test rows in 2024 (24h / 48h). On these rows the operational Historical Forecast and training Archive Best Match features were identical, so all point metrics and 80% interval coverage were also identical. The maximum absolute feature difference was 0.0; this is not an independent comparison with explicitly selected ERA5.

| Split | Horizon | n | MAE | Within 1 category | Exact category | F1 at 55.5 | 80% coverage: Winter / Pre-Monsoon / Monsoon / Post-Monsoon |
|---|---:|---:|---:|---:|---:|---:|---|
| 2023 validation | 24h | 8,114 | 39.17 | 92.36% | 51.12% | 0.8458 | 77.0 / 77.3 / 83.6 / 85.3% |
| 2023 validation | 48h | 8,123 | 40.63 | 91.00% | 48.17% | 0.8375 | 77.6 / 78.4 / 82.0 / 86.0% |
| 2024 test | 24h | 6,401 | 34.87 | 92.53% | 50.43% | 0.8382 | 79.0 / 79.8 / 89.5 / 66.8% |
| 2024 test | 48h | 6,095 | 35.98 | 91.81% | 48.73% | 0.8177 | 79.3 / 77.6 / 89.5 / 68.9% |

These are the same scores as Archive Best Match inputs on the same rows; 2024 MAE and coverage changes are 0.00, and 2023 changes are 0.00 after the warm-up hours were included. Full machine-readable values and API parameters are in `reports/operational_weather_validation.json`. This validates the Historical Forecast API's values for these historical years and coordinates; it does not mean the model was trained on as-issued archived forecast vintages for every historical row.

The 24h daily gate passes on the 2024 test only. On 2023 validation, the tested 01:00 and 15:00 forecast/past mix CIs include zero; the Previous Runs fields are incomplete and its standalone day-1 proxy showed no improvement. App skill therefore depends on the quality of the forecast weather available at runtime. The complete Historical Forecast series has an overall 24h daily gain in both 2023 and 2024, but this does not establish skill for every forecast vintage. The 48h card displays the seasonal average because its 2024 CI includes zero. See [`daily_outlook_backtest.md`](daily_outlook_backtest.md) for the by-season and by-quarter stability check.
