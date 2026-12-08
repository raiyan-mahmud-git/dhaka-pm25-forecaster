# Live CAMS source decision and backtest

Assessment date: 2026-12-08. Original model artifacts were not changed. No GitHub workflow was run or edited.

## Decision

**The per-horizon 2024 paired-CI gate passes at 24h and fails at 48h.** The 24h interval is fully below zero. The 48h interval includes zero and is labeled low confidence in the app. The app uses Open-Meteo CAMS Global PM2.5 with separate `live_24h.joblib` and `live_48h.joblib` artifacts. This is a coarse modeled grid estimate, not a Darussalam monitor measurement. If the newest CAMS value is more than two hours old or an Open-Meteo API call fails, the app shows a clearly labeled train-fitted seasonal baseline instead of model forecasts.

The CAMS grid is not equivalent to the Darussalam monitor. Forecast errors drift by year, and neither source file gives a per-row run initialization/lead. The model has only a 2024 hindcast check; there is no measured 2025–2026 comparison and no evaluation against CAMS’s own forecast. The 48h model is low confidence under the paired-CI gate. Inference discards future-valid timestamps and uses PM values valid no later than issue time. Open-Meteo’s historical response does not provide archived run IDs, so a strict replay of what was available at each historical issue time is not possible.

## Data, licence, alignment and lead time

- Mendeley data: Rahman et al. (2026), [Dhaka Division CAMS forecast + ERA5 dataset, DOI 10.17632/htz4fhttr4.1](https://data.mendeley.com/datasets/htz4fhttr4/1), CC BY 4.0. Dhaka is an ADM2 polygon area-weighted series, not a point at Darussalam.
- Live/backtest API: [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api), `domains=cams_global`. Requested at Darussalam coordinates; API returned grid coordinates `23.800003, 90.399994`, PM₂.₅ in µg/m³, and roughly 45 km native resolution. Free API use is non-commercial; Open-Meteo/CAMS attribution applies per its [terms](https://open-meteo.com/en/terms).
- Mendeley UTC timestamps were converted to `Asia/Dhaka` (UTC+6); Open-Meteo was requested in `Asia/Dhaka`. Model inputs/targets are local hour-ending labels.
- Lag convention: positive `k` maps source valid timestamp `t-k` to Darussalam issue timestamp `t`. Train overlap (2015–2022) selected `k=+2h` (max correlation 0.5711); this lag stayed fixed for validation/test. Mendeley peaks at +1h in 2023/2024; Open-Meteo peaks at +2h in 2023 and is effectively tied at +1/+2h in 2024.
- Upstream CAMS Global publishes 00 and 12 UTC forecast runs twice daily with a five-day horizon. Open-Meteo interpolates native three-hour CAMS Global values to hourly and updates every 12 hours ([Open-Meteo docs](https://open-meteo.com/en/docs/air-quality-api), [Copernicus CAMS docs](https://ads.atmosphere.copernicus.eu/datasets/cams-global-atmospheric-composition-forecasts)). Neither historical series contains per-row initialization time, so the exact forecast cycle and lead for each timestamp cannot be established; no fixed lead is claimed.

## Historical Open-Meteo request and product comparison

A `start_date=2023-01-01&end_date=2024-12-31` request returned all **17,544 of 17,544 hourly** CAMS Global PM₂.₅ values; historical queries are not limited to the 92-day `past_days` parameter. On identical hours, Open-Meteo vs Mendeley had correlation 0.951, mean bias +4.24 µg/m³, and MAE 7.26 µg/m³ (Open-Meteo minus Mendeley). Same-hour alignment was best (k=0, r=0.951). The series share CAMS Global lineage but differ spatially: Mendeley weights district-intersecting grid cells; Open-Meteo returns a selected grid cell.

| Season | N | OM − Mendeley bias | MAE | r |
|---|---:|---:|---:|---:|
| Winter | 5,784 | +9.12 | 11.21 | 0.930 |
| Pre-Monsoon | 4,416 | +1.93 | 6.94 | 0.896 |
| Monsoon | 5,856 | +0.67 | 3.31 | 0.923 |
| Post-Monsoon | 1,488 | +6.20 | 8.40 | 0.929 |

## Lag-correlation curve

Pearson r between Darussalam PM₂.₅ at `t` and source PM₂.₅ shifted forward by lag `k`; positive lag means source timestamp `t-k`. The +2h lag was selected only on train overlap.

| k (hours) | Mendeley 2015–22 train | Mendeley 2023 | Mendeley 2024 | Open-Meteo 2023 | Open-Meteo 2024 |
|---:|---:|---:|---:|---:|---:|
| -3 | 0.4846 | 0.6347 | 0.6404 | 0.6209 | 0.6256 | |
| -2 | 0.5087 | 0.6568 | 0.6600 | 0.6513 | 0.6487 | |
| -1 | 0.5324 | 0.6759 | 0.6762 | 0.6792 | 0.6702 | |
| 0 | 0.5530 | 0.6896 | 0.6863 | 0.7020 | 0.6870 | |
| 1 | 0.5667 | 0.6945 | 0.6887 | 0.7165 | 0.6978 | |
| 2 | 0.5711 | 0.6896 | 0.6832 | 0.7192 | 0.6979 | |
| 3 | 0.5620 | 0.6739 | 0.6686 | 0.7080 | 0.6862 | |

## Existing Set A model on common 2024 rows

Deployed Set A LightGBM models remain unchanged. Within each horizon, all three input conditions and the damped seasonal baseline use the exact same established common test rows. Season is determined at target hour. “Within one category” means EPA-category distance ≤1; F1 positive threshold is 55.5 µg/m³.

| Horizon | Input | Season | N | MAE | Within 1 category | F1 ≥55.5 |
|---:|---|---|---:|---:|---:|---:|
| 24h | Measured Darussalam inputs | Overall | 6,401 | 32.72 | 94.2% | 0.861 |
| 24h | Measured Darussalam inputs | Winter | 2,155 | 53.25 | 94.8% | 0.956 |
| 24h | Measured Darussalam inputs | Pre-Monsoon | 1,478 | 30.47 | 94.2% | 0.834 |
| 24h | Measured Darussalam inputs | Monsoon | 2,370 | 13.97 | 94.4% | 0.259 |
| 24h | Measured Darussalam inputs | Post-Monsoon | 398 | 41.59 | 89.2% | 0.828 |
| 24h | Raw Open-Meteo CAMS inputs | Overall | 6,401 | 41.26 | 88.0% | 0.799 |
| 24h | Raw Open-Meteo CAMS inputs | Winter | 2,155 | 67.77 | 90.4% | 0.952 |
| 24h | Raw Open-Meteo CAMS inputs | Pre-Monsoon | 1,478 | 38.31 | 86.3% | 0.612 |
| 24h | Raw Open-Meteo CAMS inputs | Monsoon | 2,370 | 18.28 | 86.9% | 0.135 |
| 24h | Raw Open-Meteo CAMS inputs | Post-Monsoon | 398 | 45.44 | 88.2% | 0.749 |
| 24h | Corrected Open-Meteo CAMS inputs | Overall | 6,401 | 36.61 | 93.5% | 0.858 |
| 24h | Corrected Open-Meteo CAMS inputs | Winter | 2,155 | 62.39 | 93.0% | 0.952 |
| 24h | Corrected Open-Meteo CAMS inputs | Pre-Monsoon | 1,478 | 30.20 | 93.2% | 0.851 |
| 24h | Corrected Open-Meteo CAMS inputs | Monsoon | 2,370 | 16.66 | 94.9% | 0.357 |
| 24h | Corrected Open-Meteo CAMS inputs | Post-Monsoon | 398 | 39.65 | 88.9% | 0.852 |
| 48h | Measured Darussalam inputs | Overall | 6,095 | 34.81 | 92.7% | 0.841 |
| 48h | Measured Darussalam inputs | Winter | 2,058 | 57.89 | 92.9% | 0.951 |
| 48h | Measured Darussalam inputs | Pre-Monsoon | 1,397 | 31.98 | 91.6% | 0.803 |
| 48h | Measured Darussalam inputs | Monsoon | 2,306 | 14.41 | 93.3% | 0.169 |
| 48h | Measured Darussalam inputs | Post-Monsoon | 334 | 45.34 | 91.9% | 0.746 |
| 48h | Raw Open-Meteo CAMS inputs | Overall | 6,095 | 38.59 | 89.3% | 0.788 |
| 48h | Raw Open-Meteo CAMS inputs | Winter | 2,058 | 61.72 | 92.8% | 0.949 |
| 48h | Raw Open-Meteo CAMS inputs | Pre-Monsoon | 1,397 | 37.80 | 88.0% | 0.592 |
| 48h | Raw Open-Meteo CAMS inputs | Monsoon | 2,306 | 17.36 | 86.7% | 0.035 |
| 48h | Raw Open-Meteo CAMS inputs | Post-Monsoon | 334 | 45.94 | 90.7% | 0.739 |
| 48h | Corrected Open-Meteo CAMS inputs | Overall | 6,095 | 35.84 | 93.8% | 0.837 |
| 48h | Corrected Open-Meteo CAMS inputs | Winter | 2,058 | 60.94 | 93.0% | 0.947 |
| 48h | Corrected Open-Meteo CAMS inputs | Pre-Monsoon | 1,397 | 31.63 | 92.6% | 0.778 |
| 48h | Corrected Open-Meteo CAMS inputs | Monsoon | 2,306 | 15.10 | 96.0% | 0.278 |
| 48h | Corrected Open-Meteo CAMS inputs | Post-Monsoon | 334 | 41.96 | 89.2% | 0.819 |

### Concentration correction fit

An OLS correction fit only on 2015–2022 matched hours: `Darussalam = 41.123 + 0.7298 × CAMS`, N=49,772. The fit was checked on 2023 validation. On Open-Meteo values, 2024 source-only MAE changed from 55.05 to 43.85 µg/m³; the remaining bias and spatial differences are substantial.

| Year/source | N | Raw MAE | Corrected MAE | Raw bias | Corrected bias |
|---|---:|---:|---:|---:|---:|
| 2023 mendeley | 8,162 | 62.03 | 51.29 | -60.60 | -31.66 |
| 2023 openmeteo | 8,160 | 57.76 | 48.74 | -55.96 | -28.26 |
| 2024 openmeteo | 7,261 | 55.05 | 43.85 | -52.07 | -23.59 |

## New live-compatible model b## Live-compatible model backtest and baseline audit

The live models use the same 14 causal PM₂.₅ lag/rolling features and 19 weather/calendar features. **PM input series by split:** train (2015–2022) uses the Mendeley Dhaka-district CAMS series; validation (2023) uses Open-Meteo CAMS Global to select settings and calibrate the conformal interval; the one-time 2024 test uses Open-Meteo CAMS Global. Weather is ERA5 through issue time for training/backtesting and the corresponding Open-Meteo forecast variables in the deployed app. The target is measured Darussalam PM₂.₅ at t+24h/t+48h. Features are filtered to values valid no later than issue time. The two live model files are separate from and do not replace the existing station-input models.

All rows below are identical within each horizon: 6,401 (24h) and 6,095 (48h). Season is assigned by target hour. Within-one-category is EPA-category distance ≤1; F1 treats target/prediction ≥55.5 µg/m³ as positive. The seasonal mean uses Darussalam’s train-only target month/hour mean. Original damped station anomaly and the station-input Set A model are reference-only because they need measured station inputs unavailable at live time. The live-model Mendeley-input row is a counterfactual input-source check, not the deployed source.

| Horizon | Method | N | MAE (µg/m³) | Within 1 category | F1 ≥55.5 |
|---:|---|---:|---:|---:|---:|
| 24h | Seasonal mean (target month, hour) | 6,401 | 37.26 | 91.6% | 0.804 |
| 24h | Damped seasonal + CAMS anomaly | 6,401 | 37.08 | 91.6% | 0.806 |
| 24h | CAMS persistence | 6,401 | 55.42 | 73.0% | 0.682 |
| 24h | Original damped seasonal + measured-station anomaly (reference only) | 6,401 | 34.82 | 92.8% | 0.855 |
| 24h | Station-input Set A model (reference only) | 6,401 | 32.72 | 94.2% | 0.861 |
| 24h | Live model, Open-Meteo inputs | 6,401 | 34.52 | 92.7% | 0.838 |
| 24h | Live model, Mendeley inputs | 6,401 | 34.42 | 92.7% | 0.837 |
| 48h | Seasonal mean (target month, hour) | 6,095 | 37.36 | 91.3% | 0.797 |
| 48h | Damped seasonal + CAMS anomaly | 6,095 | 37.41 | 91.4% | 0.798 |
| 48h | CAMS persistence | 6,095 | 56.98 | 70.2% | 0.658 |
| 48h | Original damped seasonal + measured-station anomaly (reference only) | 6,095 | 36.66 | 91.8% | 0.833 |
| 48h | Station-input Set A model (reference only) | 6,095 | 34.81 | 92.7% | 0.841 |
| 48h | Live model, Open-Meteo inputs | 6,095 | 36.23 | 92.1% | 0.816 |
| 48h | Live model, Mendeley inputs | 6,095 | 36.27 | 92.1% | 0.816 |

The corrected **damped seasonal + CAMS anomaly** baseline first subtracts the Mendeley CAMS input’s own month/hour climatology, then adds that anomaly to the measured Darussalam train-only month/hour seasonal mean, damped by a scalar φ. φ is fit only on 2015–2022, separately by horizon: **0.1197 (24h)** and **0.0537 (48h)**. Its CAMS anomaly center is built from train-only CAMS values. CAMS persistence is simply the latest lag-aligned CAMS PM value, carried forward to the target. The seasonal-mean baseline requires only the train-only Darussalam seasonal map.

### Paired weekly-block bootstrap

Entries are 95% paired bootstrap intervals for `MAE(live Open-Meteo model) − MAE(baseline)`; negative favors the live model. The same test rows are resampled in weekly blocks (2,000 replicates).

**24h (N=6,401)**

| Baseline | Live minus baseline MAE 95% CI |
|---|---:|
| Seasonal mean (target month, hour) | [-4.75, -0.75] |
| Damped seasonal + CAMS anomaly | [-4.36, -0.78] |
| CAMS persistence | [-27.43, -14.73] |
| Original damped seasonal + measured-station anomaly (reference only) | [-1.77, +1.06] |

**48h (N=6,095)**

| Baseline | Live minus baseline MAE 95% CI |
|---|---:|
| Seasonal mean (target month, hour) | [-2.99, +0.49] |
| Damped seasonal + CAMS anomaly | [-2.90, +0.34] |
| CAMS persistence | [-27.59, -14.37] |
| Original damped seasonal + measured-station anomaly (reference only) | [-1.51, +0.60] |

### Gate and interpretation of the earlier 42.62 / 39.80 values

The decision rule is per horizon: the paired weekly-block 95% CI for live-model-minus-best-live-baseline MAE must be fully below zero. At 24h the model scores 34.52 vs the CAMS-damped baseline at 37.08 (CI [-4.36, -0.78]), so 24h passes. At 48h it scores 36.23 vs the seasonal mean at 37.36 (CI [-2.99, +0.49]), so 48h fails the demonstration gate and is shown as low confidence (“no demonstrated improvement over the seasonal average”).

The previous **42.62 / 39.80** comparison was produced by centering raw CAMS PM around Darussalam’s station month/hour means, then adding a damped anomaly whose φ had also been fit from station anomalies. That mixes the CAMS level/climatology with the station climatology; it is not a source-centered CAMS anomaly baseline. It has been replaced by the definition above. The old baseline scored 42.62 (24h) and 39.80 (48h); the corrected scores are **37.08** and **37.41**. Its former apparent 48h improvement was a construction artifact, not a real horizon improvement: after fixing the baseline, 48h is 0.33 µg/m³ worse than 24h, and each horizon also has a different fixed set of target rows.

### Input-source comparison and the +4.24 µg/m³ offset

The same live model, weather inputs, target rows, and targets were used for the side-by-side 2024 comparison; only the PM input series changed. Mendeley’s input series is area-weighted across Dhaka district; Open-Meteo supplies a CAMS Global grid cell. Over their matched 2023–2024 hours Open-Meteo averages **+4.24 µg/m³** over Mendeley; the difference is +4.77 in 2023 and +3.71 in 2024. The app applies **no fixed +4.24 correction**: it uses raw Open-Meteo inputs. The model was exposed to Open-Meteo inputs during validation and test, and its 2024 scores are close for both sources, so this domain difference is represented in the validation/test results rather than removed by a constant adjustment. This does not establish that the two products are interchangeable in every period.

| Horizon | 2024 PM inputs | N | MAE | Within 1 category | F1 ≥55.5 |
|---:|---|---:|---:|---:|---:|
| 24h | Open-Meteo CAMS Global | 6,401 | 34.52 | 92.7% | 0.838 |
| 24h | Mendeley Dhaka-district CAMS | 6,401 | 34.42 | 92.7% | 0.837 |
| 48h | Open-Meteo CAMS Global | 6,095 | 36.23 | 92.1% | 0.816 |
| 48h | Mendeley Dhaka-district CAMS | 6,095 | 36.27 | 92.1% | 0.816 |

### CAMS-feature ablation and selection
Three feature variants were evaluated on the same 2023 validation and identical 2024 rows. The full model is the current 33-feature Set A model. Weather/calendar-only removes all PM₂.₅ features. Long-window-only retains the 24h and 168h rolling PM means plus weather/calendar features. The final selection rule was lowest 2023 validation MAE; full won for both horizons.
| Horizon | Variant | 2023 validation MAE | 2024 test MAE | Within 1 category | F1 ≥55.5 | 2024 paired CI vs best live baseline |
|---:|---|---:|---:|---:|---:|---:|
| 24h | Full live model | 39.45 | 34.52 | 92.7% | 0.838 | [-4.36, -0.78] |
| 24h | Weather + calendar only (no PM) | 39.64 | 34.86 | 92.7% | 0.840 | [-3.76, -0.64] |
| 24h | Long-window CAMS PM only | 39.98 | 34.89 | 92.6% | 0.837 | [-4.00, -0.37] |
| 48h | Full live model | 40.91 | 36.23 | 92.1% | 0.816 | [-2.99, +0.49] |
| 48h | Weather + calendar only (no PM) | 41.01 | 36.40 | 92.4% | 0.821 | [-2.59, +0.44] |
| 48h | Long-window CAMS PM only | 41.24 | 36.52 | 92.1% | 0.817 | [-2.53, +0.66] |

Weather/calendar-only removes all PM features (short lags and rolling means) and is within paired weekly-block noise of full: the 2023 validation CI for its minus full MAE is [-0.69, +1.03] at 24h and [-0.72, +0.94] at 48h; the corresponding 2024 CIs are [-0.40, +1.14] and [-0.80, +1.10]. Its point MAE is 0.19 / 0.10 worse in validation and 0.33 / 0.17 worse in test. **Recommendation:** at the next retraining, consider dropping the CAMS PM features, including the short lags (the weather/calendar-only variant removes all PM features), unless new validation evidence shows a clear gain. That variant has no PM-input staleness sensitivity; the current full model still uses the full set because it had the lowest 2023 validation MAE. The app’s >2h fallback remains useful either way to avoid presenting stale model forecasts as current.

The long-window-only variant was worse in validation by 0.53 (24h) and 0.33 (48h), so it was not selected.

### Random trailing-hour training mask check

The full model was retrained with 15% of training rows augmented by randomly masking 1–3 trailing CAMS hours, rebuilding features with the same three-hour causal fill. It was not adopted: at 24h validation MAE improved 39.45→39.24, but 2024 MAE worsened 34.52→34.65; at 48h validation worsened 40.91→40.95 and test worsened 36.23→36.35. The adoption rule required validation improvement and no test regression. The saved live model files therefore remain the unmasked models.

### Sensitivity to missing newest CAMS hours

For each fixed 2024 issue row, the PM feature window was rebuilt with the newest 3, 6, or 12 hourly CAMS inputs set to NaN, or replaced with each corresponding value from 12 hours earlier. All non-PM features and test rows remained fixed. The table gives the MAE change from normal Open-Meteo-input scoring (positive is worse).
| Horizon | Latest hours changed | Set to NaN ΔMAE | Replace from 12h earlier ΔMAE |
|---:|---:|---:|---:|
| 24h | 3 | +2.48 µg/m³ | +1.93 µg/m³ |
| 24h | 6 | +4.17 µg/m³ | +2.75 µg/m³ |
| 24h | 12 | +3.48 µg/m³ | +2.69 µg/m³ |
| 48h | 3 | +0.65 µg/m³ | +0.63 µg/m³ |
| 48h | 6 | +2.00 µg/m³ | +1.53 µg/m³ |
| 48h | 12 | +6.64 µg/m³ | +2.85 µg/m³ |

For the newest 1/2/3 inputs set to NaN, MAE changes are +2.97/+2.50/+2.48 at 24h and +0.62/+0.31/+0.65 at 48h. The online guard is based on the age of the newest valid value: older than two hours, or either Open-Meteo API failing, triggers seasonal baseline forecasts rather than the live model. At exactly two hours, the model path remains eligible. PM features still forward-fill at most three hours, but the freshness rule prevents the model from being presented when the source timestamp is older than the limit. The app does not substitute 12h-old values.

### Live-path parity and API fallback

The checked-in `tests/fixtures/openmeteo_live_parity_2024.json` contains 20 saved winter/monsoon response snapshots. The parity test parses them through the app’s Open-Meteo adapters and inference feature path, checks the +2h PM source lag, clips every feature input after issue time, and compares all 33 feature values against the recorded training rows. The older `test_training_inference_feature_and_prediction_parity` was previously skipped because `tests/fixtures/parity_cases.json` was absent; the fixture is now present and that test runs. Open-Meteo responses use Streamlit’s 30-minute cache, 12s weather / 20s CAMS request timeouts, and retry handling for network errors, 5xx, and 429 (including `Retry-After`). API failure or CAMS age over two hours yields labeled month/hour seasonal baseline forecasts. The About page retains Open-Meteo, CAMS, and CC BY 4.0 attribution.

### Conformal interval coverage by season

| Horizon | Season | N | Coverage | Mean width (µg/m³) |
|---:|---|---:|---:|---:|
| 24h | Overall | 6,401 | 92.4% | 142.9 |
| 24h | Winter | 2,155 | 89.5% | 208.0 |
| 24h | Pre-Monsoon | 1,478 | 91.0% | 134.8 |
| 24h | Monsoon | 2,370 | 97.0% | 88.9 |
| 24h | Post-Monsoon | 398 | 85.2% | 141.8 |
| 48h | Overall | 6,095 | 91.9% | 147.2 |
| 48h | Winter | 2,058 | 87.9% | 215.2 |
| 48h | Pre-Monsoon | 1,397 | 90.6% | 140.0 |
| 48h | Monsoon | 2,306 | 97.2% | 91.3 |
| 48h | Post-Monsoon | 334 | 85.9% | 143.9 |

## CAMS source error drift by year

Bias is source minus measured Darussalam. Mendeley district series is used through 2022; Open-Meteo CAMS Global is used in 2023–2024. Spatial product changes as well as CAMS operational upgrades may contribute; without run metadata this cannot be attributed to a specific upgrade.

| Year | Series | N | Bias | MAE | r |
|---:|---|---:|---:|---:|---:|
| 2015 | Mendeley Dhaka district | 3,839 | -27.57 | 51.74 | 0.234 |
| 2016 | Mendeley Dhaka district | 5,650 | -33.62 | 45.31 | 0.251 |
| 2017 | Mendeley Dhaka district | 7,836 | -2.92 | 41.28 | 0.579 |
| 2018 | Mendeley Dhaka district | 7,397 | +12.98 | 39.90 | 0.780 |
| 2019 | Mendeley Dhaka district | 5,834 | -21.83 | 39.60 | 0.704 |
| 2020 | Mendeley Dhaka district | 7,836 | -37.83 | 41.71 | 0.762 |
| 2021 | Mendeley Dhaka district | 3,527 | -35.86 | 37.96 | 0.726 |
| 2022 | Mendeley Dhaka district | 7,898 | -57.71 | 58.41 | 0.761 |
| 2023 | Open-Meteo CAMS Global | 8,160 | -55.96 | 57.76 | 0.719 |
| 2024 | Open-Meteo CAMS Global | 7,261 | -52.07 | 55.05 | 0.698 |

2022 source MAE rises to 58.41 µg/m³; 2023 and 2024 Open-Meteo source MAE is 57.76 and 55.05. The calibration is source imperfect and drifts over time.

## Measured truth during live period

`OPENAQ_API_KEY` is not set. This step was skipped and no OpenAQ query was made.

## Obsolete AirNow runtime code (retained)

- `.github/workflows/update-pm25.yml` — retired AirNow workflow; owner disabled it. This task did not run or edit it.
- `src/data/update_recent_pm25.py` — AirNow cache updater.
- `src/data/airnow.py` — historical AirNow parsing/fetch utilities.

## Reproduction artifacts

- `src/models/train_live_compatible.py` — alignment, training and validation; writes the separate live model artifacts. Run `python -m src.models.audit_live_model` afterward to refresh the corrected identical-row comparison and app gate without retraining or overwriting those models.
- `models/live_metrics.json` — model metrics, interval calibration and gate.
- `models/live_audit.json` — corrected identical-row baseline, bootstrap, source-input and staleness audit.
- `models/live_ablation.json` — feature ablation, validation selection and random trailing-hour masking results.
- `src/models/audit_live_model.py` — reproduces the corrected fixed-row audit without retraining or overwriting models.
- `src/models/run_live_ablation.py` — evaluates feature ablations and masking augmentation; selected 2023 variant and 2024 results are in the ablation JSON.
- `models/live_24h.joblib`, `models/live_48h.joblib` — separate live-compatible models.
- `data/raw/openmeteo/cams_global_darussalam_2023_2024.json` is locally cached and gitignored.
