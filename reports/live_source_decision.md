# Live source decision and weather-only outlook assessment

Updated 2026-12-08. Deployed live features are weather and calendar only. Optional CAMS PM2.5 is display-only. The app provides an expected range, not a health verdict.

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

The full-model ablation trained on Mendeley Dhaka-district CAMS PM for 2015–2022, selected settings on Open-Meteo CAMS Global for 2023, and tested on Open-Meteo for 2024. Deployed weather/calendar models do not consume either PM series. Training weather is ERA5; live weather is from the Open-Meteo forecast API. Targets are measured Darussalam PM2.5.

The PM-input ablation selected a +2-hour alignment (source t−2h to issue time t). Weather/calendar-only deployment has no PM alignment. The CAMS data sources lack per-row initialization and lead metadata, so exact run-cycle/lead cannot be identified; CAMS Global runs twice daily at 00/12 UTC, with a five-day horizon, and Open-Meteo interpolates native 3-hour values to hourly. Historical valid-time data do not expose archived run vintages, so the backtest is not a strict as-issued replay.

There is no measured check for 2025–2026. If model weather is unavailable or over two hours old, the app shows a labeled seasonal baseline. CAMS PM API failure does not block the outlook. Since PM is not a model feature, CAMS PM freshness has no effect on predictions; only model-weather age controls the two-hour fallback.

## Parity fixture and attribution

`tests/fixtures/parity_cases.json` is 179,524 bytes. Expected feature values are read from `data/processed/darussalam_features.parquet`, the training pipeline output; they are not generated by the app path under test. The saved inputs and predictions are serialized for app-path parity. Attribution: Ansari and Rafi, CAMS-BD, Mendeley DOI 10.17632/hwmzyh5w4w.1, CC BY 4.0; matching weather uses Open-Meteo ERA5 and applicable Open-Meteo terms. The fixture is checked in, so the parity test is not skipped.

The forecast page says ‘Expected range for tomorrow’ and ‘Expected range for 48 hours ahead’, shows 10–90% intervals, gives no safe/unsafe verdict, and says it does not use today’s measured readings. Any optional current CAMS PM is labeled ‘Modeled estimate, may differ from what you see’ and is not a model feature. The About page retains Open-Meteo, CAMS, and CC BY 4.0 attribution.
