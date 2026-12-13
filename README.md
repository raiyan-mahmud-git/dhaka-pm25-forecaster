# Dhaka PM2.5 Outlook (24h & 48h)

An end-to-end machine learning project that forecasts hourly **PM2.5 (µg/m³)** in Dhaka **24 and 48 hours ahead**, then summarizes each target calendar day and its four six-hour day parts using US EPA 2024 AQI breakpoints and conformal uncertainty ranges.

> **Project status (2026-12-12):** Live outlooks use modeled Open-Meteo forecast weather and calendar features, not today’s measured PM₂.₅. The 24h daily-mean gate passed on the 2024 test only; the 2023 validation CIs include zero at both tested visit times, and the 2023 Previous Runs data are incomplete. A standalone day-1 forecast proxy showed no improvement, so usefulness depends on the quality of weather forecasts used. The 48h card shows the train-fitted seasonal average because its backtest CI includes zero. Validation is a hindcast, with no measured check for 2025–2026 and no comparison with CAMS’s own operational forecast. October has no demonstrated skill; its 2024 range coverage was low. If weather is stale or unavailable, the app shows a labeled seasonal baseline. See [`reports/operational_daily_weather_validation.md`](reports/operational_daily_weather_validation.md) and [`reports/archive_best_match_vs_era5.md`](reports/archive_best_match_vs_era5.md).

## Live app

Try the [Dhaka Air outlook](https://dhaka-air-forecast.streamlit.app/). If Streamlit has paused the app after inactivity, click **“Yes, get this app back up!”** on the app page and wait for it to wake.

---

## 1. Data Sources, Attribution & Usage Terms (**Measured** vs **Modeled**)

| Role | Source | Type | Coverage & Notes |
|---|---|---|---|
| **Training target & historical measured-input model features** | **CAMS-BD** (Department of Environment, Bangladesh — `Darussalam`, Mirpur, Dhaka) | **MEASURED** (ground station) | Hourly `2012-11-01 01:00` → `2025-01-01 00:00` (`Asia/Dhaka`, hour-ending). `86,974 / 106,656` valid PM2.5 hours (`81.5%`). |
| **Live forecast inputs** | **[Open-Meteo Weather Forecast API](https://open-meteo.com/en/docs)** | **MODELED** | Weather forecast variables plus calendar features. Deployed live models do not use PM₂.₅ inputs. An optional CAMS Global PM₂.₅ estimate may be displayed separately; it is modeled, may differ from local measurements, and does not affect forecasts. |
| **Historical weather features** | **[Open-Meteo Archive API](https://open-meteo.com/en/docs/historical-weather-api)** (default Best Match at `23.796°N, 90.381°E`) | **MODELED** | The archived request omitted `models=era5`, so these are default Best Match values, not ERA5-only. The `era5_*` feature and cache names are legacy. Weather was shifted `+1h` to match CAMS-BD hour-ending timestamps. A 2012–2024 comparison against explicit ERA5 found a visible series change around 2017; the old cache lacks enough model metadata to name the precise switch. |
| **Forecast-realism & historical Embassy comparison** | **Open-Meteo Previous Runs / Historical Forecast API** (`MODELED`) & **AirNow archive** (U.S. EPA / U.S. Dept. of State, US Embassy Dhaka `DK1010001`, historical **MEASURED**) | **MODELED** / **MEASURED** | Used to audit Set B NWP forecast degradation and cross-check historical extreme spikes (`≥ 400 µg/m³`). AirNow Embassy transmission was halted in March 2025; it is not a live source. The latest PM2.5 row found in sampled archives is dated 2025-03-24. |

### Licences, Attribution & Download Instructions
- **CAMS-BD (Primary Measured Data):** Ansari, Nafis Wadud; Rafi, Abid Hasan — *CAMS-BD: Hourly Air Quality and Meteorological Measurements Dataset*, Mendeley Data, DOI: [`10.17632/hwmzyh5w4w.1`](https://data.mendeley.com/datasets/hwmzyh5w4w/1). Licensed under **CC BY 4.0** (*Creative Commons Attribution 4.0 International*). Raw data is **not** committed to git (`data/raw/` and `data/processed/` are in `.gitignore`). The small derived history/demo CSVs in `app/data/` are included under their respective data licences with attribution; `recent_pm25.csv` and other live readings are excluded. Download `CAMS-BD.zip` from Mendeley Data and extract the four `.xlsx` files into `data/raw/CAMS-BD/` to regenerate the PM2.5 summaries/sample. Matching demo weather is Open-Meteo Archive API default Best Match, not explicitly selected ERA5.
- **CAMS PM source for feature experiments:** Rahman et al. (2026), *A District-Level CAMS Forecast–ERA5 Reanalysis PM-Based Air-Quality Index Proxy and Meteorological Dataset for Dhaka Division*, Mendeley Data, DOI [`10.17632/htz4fhttr4.1`](https://data.mendeley.com/datasets/htz4fhttr4/1), CC BY 4.0. Its Dhaka series is district-area weighted, not a monitor measurement. It was used in earlier PM-feature experiments and the target-hour CAMS proxy assessment; the deployed live model does not use this dataset as a PM input or target. Optional display-only current PM may come from [Open-Meteo CAMS Global](https://open-meteo.com/en/docs/air-quality-api). Open-Meteo's free API is non-commercial; see its [terms](https://open-meteo.com/en/terms).
- **Open-Meteo.com:** Weather data is provided by [Open-Meteo.com](https://open-meteo.com/) using the Archive API's default Best Match and the Forecast API. Per [Open-Meteo's Terms of Use](https://open-meteo.com/en/terms), the Free API is for **non-commercial use only** (< 10,000 API calls/day, 5,000/hour, 600/minute); commercial use requires a paid API subscription.
- **AirNow (US Embassy Dhaka):** Historical hourly PM2.5 observations for station `DK1010001` are sourced from U.S. EPA / U.S. Department of State **AirNow** (`files.airnowtech.org`). Embassy data transmission was halted on 2025-03-04 due to funding constraints ([AP](https://apnews.com/article/8270927bbd0f166238243ac9d14bce03), [CBS](https://www.cbsnews.com/news/state-department-stops-reporting-air-quality-levels/)); sampled archive files contain PM2.5 through 2025-03-24, but no later rows were found in boundary probes. Treat AirNow as historical-only, not a runtime source.

---

## Licence

The project code is licensed under the [MIT License](LICENSE). Raw source data is not included. Derived CAMS-BD PM2.5 summaries/demo data in `app/data/` are included under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) with the attribution above; the matching modeled demo weather is from Open-Meteo and uses its stated licence/terms. Live readings are excluded.

---

## 2. Setup & Reproducing Each Phase

- **Python version:** `3.14.0` (pinned in `.python-version` and selected for the Streamlit Community Cloud app).
- **Runtime dependencies:** `pip install -r requirements.txt` installs the minimal root Streamlit app stack. Saved-model compatibility pins are kept exact for NumPy, scikit-learn, LightGBM and joblib.
- **Training and data dependencies:** `pip install -r requirements-train.txt` adds openpyxl, SHAP and Matplotlib.
- **Development and tests:** `pip install -r requirements-dev.txt` includes the training stack and pytest. Run `python -m pytest -q`; local CI/checkouts should use the same command and dev requirements.

```bash
# 1. Install the full training/data stack (for training and reproducing reports)
pip install -r requirements-train.txt

# 2. Phase 1: Clean raw CAMS-BD Darussalam data -> data/processed/darussalam_hourly_clean.parquet
python -m src.data.clean_cams

# 3. Fetch & cache Open-Meteo Archive default Best Match -> data/raw/openmeteo/ & data/processed/openmeteo_era5_darussalam.parquet (legacy cache name)
python -m src.data.fetch_openmeteo

# 4. Build causal Set A & Set B features + 48h-purged splits -> data/processed/darussalam_features.parquet
python -m src.data.prepare_dataset

# 5. Phase 2: Train baselines, Ridge, and LightGBM (5-fold TimeSeriesSplit + rolling-origin eval)
#    Saves best_model_{24,48}h.joblib and models/metrics.json
python -m src.models.train

# 6. Phase 3: SHAP, predicted-vs-actual, CQR quantile models (q10/q50/q90), log-target check & confusion matrix
#    Updates models/metrics.json with CQR deltas & generates reports/figures/05..10_*.png
python -m src.models.error_analysis
```

> **Note on Open-Meteo reproducibility:** Results were produced from cached Open-Meteo downloads made on **2026-12-06**; re-downloading may differ slightly if the archive is updated.

---

## 3. Historical Station-Input Set A Results (2024 Test; Not the Deployed Live Model)

These are results for the **historical measured-Darussalam-input Set A models**, not the currently deployed weather/calendar-only live models. Hyperparameters and feature selection used validation (`2023-01` → `2023-12-29`) and training CV only; 2024 was held out, with 48-hour purge buffers between splits.

**Base rates (`≥ 35.5 µg/m³` / `≥ 55.5 µg/m³`):** `train`: `70.4% / 51.8%` | `val`: `79.4% / 63.8%` | `test`: `79.7% / 59.9%`.

All historical station-input models below are scored on the exact same rows where target, `pm25_current`, and the damped-anomaly input exist (`N = 6,401` at 24h; `N = 6,095` at 48h). CIs are 95% weekly block-bootstrap intervals.

| Horizon | Model / Baseline | MAE (µg/m³) | 95% Bootstrap CI | RMSE (µg/m³) | Within-1-Cat Acc | F1 (`≥ 35.5`) | F1 (`≥ 55.5`) |
|---|---|---:|---|---:|---:|---:|---:|
| **t+24h** | **`LightGBM (Set A)` (Historical measured-input model; not deployed live)** | **`32.72`** | **`[26.93, 38.71]`** | **`56.42`** | **`94.2%`** | **`90.4%`** | **`86.1%`** |
| **t+24h** | Damped Seasonal + Anomaly (`φ=0.505`) | `34.82` | `[28.54, 41.30]` | `58.60` | `92.8%` | `89.1%` | `85.5%` |
| **t+24h** | Seasonal Mean `(month, hour)` | `37.26` | `[30.08, 43.94]` | `61.49` | `91.6%` | `87.1%` | `80.4%` |
| **t+24h** | Persistence (`tomorrow = today`) | `41.66` | `[34.23, 49.92]` | `71.20` | `89.4%` | `88.4%` | `82.2%` |
| **t+24h** | Always-Positive | `—` | `—` | `—` | `—` | `87.9%` | `73.4%` |
| **t+48h** | **`LightGBM (Set A)` (Historical measured-input model; not deployed live)** | **`34.81`** | **`[28.53, 41.48]`** | **`58.96`** | **`92.7%`** | **`88.3%`** | **`84.1%`** |
| **t+48h** | Damped Seasonal + Anomaly (`φ=0.289`) | `36.66` | `[30.17, 43.63]` | `60.84` | `91.8%` | `87.6%` | `83.3%` |
| **t+48h** | Seasonal Mean `(month, hour)` | `37.36` | `[30.76, 43.84]` | `62.01` | `91.3%` | `86.6%` | `79.7%` |
| **t+48h** | Persistence (`t+48h = today`) | `46.29` | `[37.70, 56.11]` | `77.17` | `85.9%` | `85.4%` | `78.8%` |
| **t+48h** | Always-Positive | `—` | `—` | `—` | `—` | `87.5%` | `72.8%` |

- **Why `Set A` instead of `Set B`:** `Set B` (which adds target-hour `t+h` weather) looked better with retrospective Archive Best Match inputs, but when scored using Open-Meteo's archived forecasts (`previous-runs-api.open-meteo.com`), the 2023 archive lacked 5 of 6 weather variables (`rh`, `ws`, `wd`, `precip`, `pressure` were 100% missing), so only **2024** is a fair comparison — and on 2024 (`N = 6,231` at 24h, `N = 5,903` at 48h, a different row set from the main results table where archived forecasts are also non-null), `Set B` with archived forecasts did not beat `Set A` (`32.88` vs `31.82` MAE at 24h; `33.76` vs `33.54` at 48h).
- **Historical station-input Set A model intervals only (not deployed live-model coverage):** its conformal 10–90% band had `79.5%` test coverage at 24h (`delta = +3.68 µg/m³`) and `80.8%` at 48h (`delta = +6.56 µg/m³`). The deployed weather/calendar-only live models have separate coverage results below.


### Deployed weather/calendar-only live-model intervals

The app displays **Likely range (about 80%)**. Each horizon uses conformalized quantile regression calibrated to 80% marginal coverage on 2023 validation rows; the 90% target is reported as a wider comparison. Both deltas use `max(q10 − y, y − q90)` and the finite-sample `higher` quantile, then clamp the lower bound at zero. Widths and EPA-category span are summarized on each split; season coverage is based on target timestamps. Post-monsoon is **October only** in this project's season mapping.

| Horizon | Target | Delta (µg/m³) | 2023 mean / median width | 2023 median EPA categories spanned | 2024 mean / median width | 2024 median categories spanned |
|---|---:|---:|---:|---:|---:|---:|
| 24h | 80% | 8.93 | 105.52 / 87.00 | 3 | 101.20 / 78.40 | 3 |
| 24h | 90% | 31.09 | 144.10 / 127.78 | 4 | 139.08 / 119.28 | 4 |
| 48h | 80% | 8.89 | 108.84 / 88.99 | 3 | 103.54 / 78.60 | 3 |
| 48h | 90% | 32.48 | 149.34 / 131.41 | 4 | 143.00 / 119.47 | 4 |

| Horizon | Calibration target | 2023 Winter / Pre-Monsoon / Monsoon / Post-Monsoon | 2024 Winter / Pre-Monsoon / Monsoon / Post-Monsoon |
|---|---:|---|---|
| 24h | 80% | 77.0% / 77.3% / 83.6% / 85.3% | 79.0% / 79.8% / 89.5% / **66.8%** |
| 24h | 90% | 86.3% / 88.5% / 93.4% / 95.1% | 88.7% / 90.9% / 96.3% / 79.4% |
| 48h | 80% | 77.6% / 78.4% / 82.0% / 86.0% | 79.3% / 77.6% / 89.5% / **68.9%** |
| 48h | 90% | 86.6% / 88.3% / 93.4% / 94.8% | 88.9% / 89.5% / 96.4% / 82.6% |

For the original single-hour live-model ranges, the app uses the 80% target. Coverage was lower in October 2024, a single-year observation: 66.8% at 24h and 68.9% at 48h, so October single-hour ranges display a coverage note. The 90% alternative is broader but also does not reach 90% in October 2024. These hourly-range figures are distinct from the daily aggregate interval coverage reported below.

**2024 monthly coverage for the deployed 80% calibration** (24h / 48h): January 78.4% / 79.5%; February 78.4% / 81.3%; March 84.0% / 86.6%; April 79.0% / 71.2%; May 78.0% / 77.5%; June 89.3% / 88.6%; July 92.1% / 93.0%; August 90.1% / 88.4%; September 84.8% / 86.1%; October 66.8% / 68.9%; November 79.8% / 78.7%; December 79.9% / 76.2%.

Coverage in the October post-monsoon group fell from 95.1% / 94.8% on 2023 validation at the 90% target to 79.4% / 82.6% on 2024 test. The target distribution and errors also shifted: October Darussalam mean PM₂.₅ rose from 78.0 µg/m³ (n=708) to 100.8 (n=398); 24h point MAE rose 26.3→46.6 µg/m³ and prediction bias changed from −13.3 to −36.3 µg/m³. At 48h, October point MAE rose 28.4→46.9 and bias changed −13.4 to −33.8 (n=708→334). This indicates stronger underprediction in October 2024; it does not establish the cause. October is the only month counted as post-monsoon, and the 2024 subgroup is smaller.

### Daily outlook backtest (2023 validation / 2024 test)

The forecast page aggregates 24 target-hour model predictions into one calendar-day mean and four local day parts: night 00–05, morning 06–11, afternoon 12–17, evening 18–23 (Asia/Dhaka). Each hourly prediction uses weather/calendar features at its issue time (`target − 24h` or `target − 48h`). The seasonal-mean comparison averages the train-fitted month/hour mean for the same target hours. All outputs are scored on identical complete target dates within each horizon and split. The former zero-difference Historical Forecast check was not an independent explicit-ERA5 comparison: the training cache also used default Best Match because `models=era5` was omitted. The `era5_*` feature names remain for model compatibility. Operationally mixed forecast/past results and source audits are in [`reports/operational_daily_weather_validation.md`](reports/operational_daily_weather_validation.md) and [`reports/archive_best_match_vs_era5.md`](reports/archive_best_match_vs_era5.md).

| Visit time | Horizon | Split | Days | Model / seasonal daily MAE (µg/m³) | Paired weekly-block 95% CI ΔMAE (µg/m³) | Model F1 ≥55.5 [95% CI] | 80% interval coverage |
|---|---:|---|---:|---:|---|---:|---:|
| 01:00 | 24h | 2023 validation | 246 | 30.12 / 30.24 | [−4.10, 3.67] | 0.893 [0.822, 0.944] | 80.1% |
| 01:00 | 24h | 2024 test | 235 | 19.86 / 23.76 | [−6.81, −1.14] | 0.917 [0.867, 0.959] | 88.5% |
| 01:00 | 48h | 2023 validation | 247 | 31.99 / 30.17 | [−2.40, 5.84] | 0.860 [0.780, 0.921] | 80.2% |
| 01:00 | 48h | 2024 test | 234 | 23.53 / 23.84 | [−4.15, 3.84] | 0.869 [0.789, 0.932] | 90.2% |
| 15:00 | 24h | 2023 validation | 246 | 26.87 / 30.24 | [−6.71, 0.04] | 0.875 [0.800, 0.931] | 80.1% |
| 15:00 | 24h | 2024 test | 235 | 20.13 / 23.76 | [−6.73, −0.81] | 0.909 [0.860, 0.949] | 88.5% |
| 15:00 | 48h | 2023 validation | 247 | 28.61 / 30.17 | [−4.63, 1.53] | 0.865 [0.783, 0.924] | 80.2% |
| 15:00 | 48h | 2024 test | 234 | 21.97 / 23.84 | [−4.43, 0.62] | 0.873 [0.797, 0.932] | 86.3% |

The daily 24h forecast passes the CI gate on the 2024 test only: its paired interval is below zero at both 01:00 and 15:00 visit-time weather mixes. On 2023 validation, neither visit-time mix shows a significant improvement; Previous Runs weather is incomplete for 2023, and the standalone day-1 proxy showed no improvement. Forecast skill depends on forecast quality. At 48h the interval includes zero, so the day-after-tomorrow card shows the seasonal average and remains **low confidence**. Daily MAE is not comparable with hourly MAE because averaging hours makes the daily target smoother. The measured-yesterday daily-mean persistence baseline is slightly better on 2024 MAE (about 19.5 µg/m³ versus about 19.9–20.1 for the model); the model's advantage is that it needs no live PM₂.₅ measurement. At other visit hours, the app applies the nearer tested interval calibration; those times were not independently scored. Per-day-part MAE, accuracy, paired CIs, recalibrated interval deltas and seasonal coverage for the tested mixes are in [`reports/operational_daily_weather_validation.md`](reports/operational_daily_weather_validation.md); the older archive-input report remains available for historical reference only.

The source comparison on identical 2024 daily rows was: explicit ERA5 MAE 21.01 / 21.77 µg/m³ at 24h / 48h (paired CIs vs seasonal baseline [−5.96, −0.04] / [−4.75, 0.17], coverage 85.1% / 84.6%); Historical Forecast 20.52 / 21.80 ([−6.40, −0.36] / [−4.33, 0.03], 86.0% / 84.6%); standalone Previous Runs day-1 / day-2 24.36 / 27.76 ([−5.46, 7.58] / [−2.89, 11.85], 89.4% / 95.7%); and 01:00 mix 19.86 / 23.53 ([−6.81, −1.14] / [−4.15, 3.84], 88.5% / 90.2%), 15:00 mix 20.13 / 21.97 ([−6.73, −0.81] / [−4.43, 0.62], 88.5% / 86.3%). The 24h gate passes on the 2024 test only: on 2023 validation the mix CIs include zero at both 01:00 (−4.10, +3.67) and 15:00 (−6.71, +0.04). The standalone Previous Runs archive is incomplete in 2023 (temperature only among six variables) and its day-1 proxy does not demonstrate improvement. This means outlook skill depends on forecast quality; the 2024 result does not show the same gain under every weather source or year. The tested mixed case replaces only future issue-time rows (22 hours at 01:00, 8 at 15:00); all remaining issue-time rows and all t−24h lags use past-side Archive Best Match. Mix deltas were calibrated on this 2023 mixture, where the Previous Runs forecast fields other than temperature were unavailable. At the actual forecast endpoint those future weather values lead by 1–22 hours at a 01:00 visit and 1–8 hours at a 15:00 visit; day-1/day-2 archived proxies are about 24/48-hour leads. The 48h card shows the seasonal average because its 2024 CI includes zero. Full details and seasonal/day-part results: [`reports/operational_daily_weather_validation.md`](reports/operational_daily_weather_validation.md).

On the complete Historical Forecast source, the 24h daily model improves over the seasonal mean in both years overall: 2023 MAE 25.15 vs 30.24 µg/m³ (Δ−5.09; paired 95% CI [−8.44, −1.96]) and 2024 20.52 vs 23.76 (Δ−3.24; [−6.40, −0.36]). The gain is smaller in 2024, but it is not an obvious overall outlier by this two-year check. Most season and quarter intervals include zero. This is distinct from the visit-time mixtures above, which show no significant 2023 gain because Previous Runs variables are incomplete. Full overall, seasonal and quarterly results are in [`reports/daily_outlook_backtest.md`](reports/daily_outlook_backtest.md).

For the daily-mean 80% ranges, 2024 winter coverage was about 91–94% at 24h and 96–97% at 48h across the two tested visit times, so winter ranges are wider than needed for an 80% target. **October has no demonstrated skill.** In the 2024 hindcast the 24h hourly interval covered 66.8% of target hours; the daily aggregate interval covered 76.5% of 17 October days. This is one year and a small daily sample. In the 2026 Smart Air monitor comparison, the 24h model-minus-seasonal MAE difference was +1.05 µg/m³ for two monitors and 31 days (point estimate, not a confidence interval). The forecast cards flag October dates as unreliable. See the full seasonal table in the operational validation report.

The `is_weekend` feature is a Friday-to-Sunday flag (`dayofweek >= 4`). Bangladesh’s weekend is Friday–Saturday, so Sunday is also flagged by the current feature. Per the no-retrain constraint, this turn records the mismatch without changing the trained feature encoding.

---

## 4. Data Quality Issues Found & Fixed

1. **Swapped `DD/MM` vs `MM/DD` Excel dates (`2012-2021.xlsx`):** Multi-day blocks in 2017–2018 and isolated rows in 2013 had month and day swapped (placing winter spikes into summer). Fixed with a 2-state chronological Viterbi dynamic program (`1,321` Darussalam timestamps corrected; duplicates dropped from `1,130` to `1`).
2. **2021 Excel serial datetimes (`Time = None`):** 2021 stored full fractional Excel serial datetimes in `Date` with `Time` left blank; parsing those recovered `3,527` valid PM2.5 hours in Jul–Dec 2021.
3. **Broken station rain sensor & patchy station weather:** Station `rain` had `95.9%` nonzero readings (`11,389` flatline hours) and `100%` missingness in 2020–2022 vs `2.2%` in 2024; station wind was `48–100%` missing in 2020/2023/2024. Replaced all weather inputs with **Open-Meteo Archive default Best Match** (`0.0%` missing). The saved `era5_*` field names are legacy.
4. **Missing 2023 archived-forecast variables & Set B optimism:** Open-Meteo's Previous Runs API lacked 5 of 6 weather variables (`rh`, `ws`, `wd`, `precip`, `pressure`) in 2023 and had a `+2.2 °C` temperature warm bias, exposing that `Set B`'s apparent advantage over `Set A` relied on retrospective Open-Meteo Archive default Best Match rather than realistic operational forecasts.

---

## 5. Key Diagnostic Figures

![2024 Test Predicted vs Actual PM2.5 (t+24h)](reports/figures/08_pred_vs_actual_24h.png)
*2024 test daily time series and hourly scatter (`t+24h`, `LightGBM Set A`): tracks seasonality closely while underpredicting extreme spikes.*

![SHAP Summary (t+24h)](reports/figures/05_shap_summary_24h.png)
*SHAP beeswarm (`t+24h`): `pm25_current`, cooler `era5_temp` (legacy feature name), winter `month_cos`, and higher `era5_pressure` (legacy feature name) drive higher PM2.5 predictions.*

![2017–2018 Chronological DD/MM Swap Fix](reports/figures/04_2017_2018_before_after_swap_fix.png)
*Darussalam 2017–2018 daily PM2.5 before vs after the Viterbi chronological `DD/MM` swap fix, removing artificial winter-in-summer spikes.*

- Station completeness & seasonality: [01_station_completeness.png](reports/figures/01_station_completeness.png), [02_dhaka_daily_pm25.png](reports/figures/02_dhaka_daily_pm25.png), [03_seasonality_diurnal.png](reports/figures/03_seasonality_diurnal.png)
- 2017–2018 chronological swap fix: [04_2017_2018_before_after_swap_fix.png](reports/figures/04_2017_2018_before_after_swap_fix.png)
- SHAP feature importance: [05_shap_summary_24h.png](reports/figures/05_shap_summary_24h.png), [06_shap_summary_48h.png](reports/figures/06_shap_summary_48h.png), [07_feature_importance_24h_48h.png](reports/figures/07_feature_importance_24h_48h.png)
- 2024 Test predicted vs actual & confusion matrix: [08_pred_vs_actual_24h.png](reports/figures/08_pred_vs_actual_24h.png), [09_pred_vs_actual_48h.png](reports/figures/09_pred_vs_actual_48h.png), [10_confusion_matrix_24h.png](reports/figures/10_confusion_matrix_24h.png)

For full plain-language error analysis, see [reports/findings.md](reports/findings.md).

---

## 6. Known Limitations
- **Single training station & retired Embassy feed:** Trained only on `Darussalam (Mirpur)`. Historical comparison against US Embassy Dhaka (Baridhara, `DK1010001`) gave `r ≈ 0.78` in 2023 (`N = 563`) and `r ≈ 0.70` in 2024 (`N = 554`). AirNow stopped transmitting Embassy data in March 2025; this comparison does not establish a current live feed.
- **CAMS comparison limitation:** The corrected target-hour CAMS comparison is an optimistic proxy because it uses CAMS PM₂.₅ at the target hour, which is not available when issuing the forecast; it is not a comparison with CAMS operational forecast output. See the [live-source assessment](reports/live_source_decision.md).
- **Single test year (`2024`):** Final test metrics reflect one calendar year (though 6-year rolling-origin evaluation on 2018–2024 also beat all baselines in every year).
- **Historical station-input intervals:** The seasonal figures immediately above are for the old measured-input Set A model only. The deployed live model has separate 2023 validation and 2024 test coverage shown in the live-model table below; October 2024 (the post-monsoon month here) coverage is under 70% at both live horizons.
- **2021 Feb–Jun gap:** Darussalam has `0%` PM2.5 measurements in Feb–Jun 2021 (`4,344h` gap).
- **Extreme spike underprediction:** Sudden early-morning winter plumes (`≥ 400 µg/m³`) are systematically underpredicted (`-106 µg/m³` bias for Hazardous hours).

---

## 7. Streamlit Dashboard

The app has four pages: **Forecast**, **History Explorer**, **Model Performance**, and **About / Data**. The forecast page uses stable, date-labeled daily cards for tomorrow and the day after tomorrow, including four day-part means; the sidebar **Dark mode** toggle switches the dashboard colors. Live forecasts use separate weather/calendar-only models with a **Likely range (about 80%)** for the daily mean. They do not use today’s measured PM₂.₅. An optional CAMS PM₂.₅ estimate is kept on About / Data only; it is display-only and may differ from a local reading. The old measured-input models remain available for historical/demo analysis. The Streamlit dashboard implementation was contributed by [@4-22](https://github.com/4-22).

![Forecast page preview showing the daily outlook, likely range, day-part summaries, and seasonal-average fallback for the 48-hour horizon](docs/screenshots/forecast-demo.png)

*Example dashboard view captured on 13 Dec 2026. Forecast values are model estimates for the dates shown; they are not monitor readings or a guarantee that the external weather service is currently available.*

### Run locally

From the repository root, install the full development stack and start the local app:

```bash
python -m pip install -r requirements-dev.txt
python -m streamlit run streamlit_app.py
```

The Streamlit Community Cloud entry point is the root `streamlit_app.py`; Cloud installs the minimal runtime stack from the root `requirements.txt`. The fuller `requirements-train.txt` and `requirements-dev.txt` are for local data work and testing. `app/streamlit_app.py` is a secondary entry point retained for deployments configured to use that path. `.streamlit/config.toml` contains shared theme and server settings.

The forecast does not require a token or CSV secret for its public, non-commercial Open-Meteo weather and CAMS Global requests. The app requests weather from Open-Meteo once per uncached page load; on the About / Data page it makes one additional optional CAMS Global request. If the weather endpoint fails, the app tries the latest published weather snapshot on `live-data`. Do not set `LIVE_PM25_CSV_URL`; the old CSV integration is retained for compatibility but is not used by the forecast page. Commercial use requires an appropriate Open-Meteo subscription.

The **Model Performance** page reads a precomputed OpenAQ comparison; the app itself makes no OpenAQ requests. The refreshed report covers 12 nearby candidates. All returned sensor metadata and hourly readings are from 2026 (sensor-history metadata spans Feb 11–Dec 9); nine monitors returned hourly values and three returned none. All 12 histories have complete, untruncated pagination. No monitor overlaps Darussalam's 2023–2024 data, so this is not a historical validation of the forecast.

To refresh locally, run `python -m src.models.build_openaq_comparison` with `OPENAQ_API_KEY` in the environment or local Streamlit secrets. The builder queries each sensor's hourly endpoint in calendar-year windows, requests 1,000 rows per page, follows OpenAQ `meta.found`, and stores page totals plus sensor `datetimeFirst`/`datetimeLast`. It retries rate limits, timeouts, and server errors with pacing/backoff, caches successful responses under the gitignored `data/cache/openaq/`, and falls back to monthly windows after annual timeouts. The builder saves a candidate report and only promotes it when monitor count and total hours do not decrease and incomplete flags do not increase. It reports monthly counts and compares eligible monitors (at least 500 valid hourly rows) against the model and a month/hour seasonal mean on identical hours. The refreshed snapshot covers nine monitors and 17,770 monitor-hours: the 24h pooled MAE difference (model minus seasonal mean) is −3.36 µg/m³ (95% day-clustered CI −5.20 to −1.54); at 48h it is −1.32 (CI −2.81 to +0.38). Thirty monitor pairs have at least 100 shared hours. Pair-specific monitor means range from 69.3 to 153.9 µg/m³ (spread 84.6). On 12 cross-network monitor pairs with identical shared hours, the AirGradient-provider DPHI-C2AHR units average 136.2 µg/m³ and Smart Air Bangladesh units 100.9 µg/m³ (ratio 1.35; gap 35.3 µg/m³); these means weight each pair's shared hours, and monitors can appear in multiple pairs.

| Network | Horizon | Hours / monitors | Model − seasonal MAE (µg/m³) | Paired day-clustered 95% CI | Result |
|---|---:|---:|---:|---:|---|
| AirGradient-provider DPHI-C2AHR | 24h | 4,261 / 6 | −6.32 | [−10.81, −2.08] | Lower MAE supported |
| AirGradient-provider DPHI-C2AHR | 48h | 4,261 / 6 | −1.96 | [−6.02, +2.16] | No demonstrated difference |
| Smart Air Bangladesh | 24h | 13,509 / 3 | −2.43 | [−3.82, −1.07] | Lower MAE supported |
| Smart Air Bangladesh | 48h | 13,509 / 3 | −1.12 | [−2.35, +0.22] | No demonstrated difference |

The network conclusions do not differ: the model improves on the seasonal-mean baseline at 24h for both groups; at 48h both intervals include zero. The builder calculates these CIs from paired hourly actual/model/baseline rows before reducing the report to summary statistics, using the same `_clustered_day_ci` helper as the pooled CI. That helper resamples calendar-day clusters and keeps all monitor rows for a sampled day together. The checked-in report stores no raw hourly predictions or weather, so those CIs cannot be reconstructed from the summary snapshot alone. Monitor means differ by tens of µg/m³ across sites, so absolute bias against any single monitor is not informative. Pair correlations and offsets describe cross-site variation, not sensor error.

#### Cache-only robustness follow-up

The current 9-monitor pooled snapshot and the earlier 7-monitor snapshot compare as follows:

| Snapshot | Horizon | Monitor-hours | Model − seasonal MAE (µg/m³) | Paired day-clustered 95% CI |
|---|---:|---:|---:|---:|
| Current, 9 monitors | 24h | 17,770 | −3.36 | [−5.20, −1.54] |
| Current, 9 monitors | 48h | 17,770 | −1.32 | [−2.81, +0.38] |
| Earlier, 7 monitors | 24h | 5,062 | −6.50 | [−10.77, −2.88] |
| Earlier, 7 monitors | 48h | 5,062 | −2.19 | [−5.71, +1.36] |

The 7-monitor figures match the previously committed aggregate report (`9602095`). This verifies the historical snapshot values; it is not a fresh refit or rerun of the old hourly weather-model pipeline.

The local cached measurements show both networks present from Nov 5 through Dec 9, 2026: 35 calendar days and 809 distinct hourly timestamps shared by the networks. The DPHI-C2AHR group contributes 4,261 monitor-hour rows from six monitors in that window; Smart Air Bangladesh contributes 1,659 rows from three monitors. The cache has no matching hourly 2026 Historical Forecast weather or saved predictions, so the window-specific forecast MAEs and the offset-removed (bias-controlled) MAEs cannot be recalculated locally. They are marked uncomputed in the report; no values are inferred from aggregate scores.

Leave-one-monitor-out differences below are pooled point estimates, with no recomputed confidence intervals. Every omission leaves a negative 24h difference; this shows the point advantage is not driven by one monitor, but does not establish significance for each reduced set.

| Network | Monitor omitted | Share of network hours | 24h ΔMAE | 48h ΔMAE |
|---|---|---:|---:|---:|
| AirGradient / DPHI-C2AHR | Mirpur-Tolarbag | 16.8% | −5.96 | −2.09 |
| AirGradient / DPHI-C2AHR | Shyamoli-Ring Road | 15.1% | −6.64 | −2.02 |
| AirGradient / DPHI-C2AHR | Mohammadpur-Dhaka Uddan | 17.0% | −6.38 | −1.75 |
| AirGradient / DPHI-C2AHR | Mohammadpur-Kaderabad Housing | 16.8% | −6.46 | −2.02 |
| AirGradient / DPHI-C2AHR | Mohammadpur-Bosila | 16.9% | −6.31 | −2.27 |
| AirGradient / DPHI-C2AHR | Mirpur-Kafrul | 17.5% | −6.17 | −1.60 |
| Smart Air Bangladesh | Mirpur, Shewrapara | 6.0% | −2.11 | −0.98 |
| Smart Air Bangladesh | Dhanmondi, Road No. 7 | 41.5% | −2.60 | −1.14 |
| Smart Air Bangladesh | Hazaribagh, Jigatola | 52.6% | −2.87 | −1.35 |

Smart Air Bangladesh point MAEs by season are below. Baseline MAE is recalculated from local cached observations and the train-fitted month/hour means. Seasonal intervals are unavailable in the aggregate snapshot.

| Horizon | Season | Hours | Days | Monitors | Model MAE | Seasonal MAE | ΔMAE |
|---:|---|---:|---:|---:|---:|---:|---:|
| 24h | Winter | 2,646 | 57 | 3 | 42.73 | 46.86 | −4.12 |
| 24h | Pre-Monsoon | 4,769 | 92 | 3 | 25.27 | 29.20 | −3.93 |
| 24h | Monsoon | 4,846 | 122 | 3 | 10.98 | 11.91 | −0.93 |
| 24h | Post-Monsoon | 1,248 | 31 | 2 | 18.90 | 17.85 | +1.05 |
| 48h | Winter | 2,646 | 57 | 3 | 46.52 | 46.86 | −0.33 |
| 48h | Pre-Monsoon | 4,769 | 92 | 3 | 26.55 | 29.20 | −2.64 |
| 48h | Monsoon | 4,846 | 122 | 3 | 11.28 | 11.91 | −0.63 |
| 48h | Post-Monsoon | 1,248 | 31 | 2 | 19.04 | 17.85 | +1.19 |

Nearby sensors are different sites from Darussalam. AirGradient describes its outdoor monitors as low-cost; for those provider records, values are indicative rather than reference-grade, and OpenAQ does not identify the exact device model. Other sensor types are reported only when stated by OpenAQ. Coverage is sparse and seasonal: seven monitors mainly cover November–December, while three have broader histories beginning in February. All query pages completed, but these 2026-only observations are not a Darussalam validation and do not overlap Darussalam's 2023–2024 record. Forecast comparisons use retrospective Open-Meteo weather. Follow [OpenAQ's terms and attribution rules](https://docs.openaq.org/about/terms) and each provider's license. No key is needed by the running app.

### Data and fallback behavior

The old “maximum difference 0” check compared Open-Meteo’s Historical Forecast API with a training cache that also used default Best Match. The training request did not pin `models=era5`, despite the cache name; this was not an independent comparison against explicit ERA5. Explicit ERA5 differs from Best Match, with a visible series change beginning in 2017 for several variables; the old cache lacks the model identity needed to name the exact switch. Follow-up backtests use Open-Meteo Previous Runs day-1 forecasts for future issue hours mixed with past-side weather. The cached Previous Runs model identity is unavailable; the 2023 archive has only temperature among the needed weather variables, while 2024 has all six. At 01:00, 22 of tomorrow's issue-time hours are future forecast values; at 15:00, 8 are. The 2024 24h daily-mean paired CI is below zero for both mixes; the 2023 validation CIs include zero at both visit times, and standalone day-1 showed no improvement. The 48h CI includes zero, so the app displays its seasonal average. See [`reports/operational_daily_weather_validation.md`](reports/operational_daily_weather_validation.md) for the source audit and complete results.

The Forecast page uses Open-Meteo weather forecast variables and calendar features. PM₂.₅ is not a model input; an optional CAMS value appears on About / Data only. Direct weather successes are cached for 30 minutes and failures for at most five minutes. The request retries timeouts, HTTP 429 and 5xx responses, and the page diagnostics/logs include the HTTP status and sanitized API reason. If the direct endpoint fails, the app tries a timestamped `weather.json` from the `live-data` branch; its generation time and newest usable hour must both be within two hours. Otherwise it shows one clearly labeled train-fitted seasonal-average card with day parts. Live forecast cards state the likely category and how many categories the about-80% range spans. The outlook gives a **Likely range (about 80%)** for the daily mean, includes four day parts, gives no safe/unsafe verdict, and notes that it does not use today’s measured readings. Daily MAE is not comparable with hourly MAE because averaging 24 hours makes the daily target smoother. The 24h winter interval covered about 93% of 2024 cases, wider than its 80% target. October coverage was lower in 2024, a single-year observation. The 48h daily outlook is marked low confidence because its paired 2024 CI includes zero. The app has no measured check for 2025–2026 and no comparison against CAMS's own forecast.

The checked-in repo does not include CAMS-BD raw or processed files. After downloading the CAMS-BD archive from Mendeley and running the cleaning and weather preparation steps above, the owner can rebuild the small local history/demo CSVs:

```bash
python -m src.data.make_app_data
```

The derived history/demo CSVs are included in the repository so History Explorer and the measured demo sample work without downloading the raw dataset. They can be regenerated with the command above, including matching demo weather. Raw CAMS-BD data, processed parquet files, and workflow-managed `recent_pm25.csv` remain gitignored. Recorded winter/monsoon Open-Meteo responses and historical inference cases are checked in under `tests/fixtures/`; the parity tests run without a local CAMS-BD download. Without CAMS-BD and prepared `data/processed/` parquet files, the measured summaries and matching demo inputs cannot be regenerated.

### Live-data workflow

The AirNow Embassy feed has stopped. The owner disabled `.github/workflows/update-pm25.yml`; its AirNow-only code is obsolete for runtime but retained in the repository: `.github/workflows/update-pm25.yml`, `src/data/update_recent_pm25.py`, and `src/data/airnow.py`. `.github/workflows/publish-weather-fallback.yml` runs hourly and on manual dispatch, makes one Open-Meteo forecast request, and publishes 121 local-hour-ending rows from 48 hours before generation through 72 hours after it, with all six weather variables. It verifies the complete range before publishing. The repository-guarded workflow has only `contents: write` permission, a concurrency group and a 10-minute timeout; its two actions are pinned to commit SHAs. It uses no API key or other configured secret. Each successful run replaces `live-data` with a fresh orphan commit containing just `weather.json`, so that branch's visible history stays at one commit. The app reads the public raw-file URL by default; set `OPENMETEO_FALLBACK_URL` in Streamlit Secrets only if using a different repository or URL.

To enable the fallback, push this workflow to the repository's default branch. In **Settings → Actions → General**, allow GitHub Actions and set workflow permissions to **Read and write permissions**; the workflow itself limits its token to `contents: write`. Then open **Actions → Publish Open-Meteo weather fallback → Run workflow** and run it on the default branch. If `live-data` does not exist, the first successful run creates it as an orphan branch. A healthy run finishes green, logs `Published <n> weather hours`, and commits `weather.json` to `live-data`; the raw file should then be available at `https://raw.githubusercontent.com/raiyan-mahmud-git/dhaka-pm25-forecaster/live-data/weather.json`. The schedule is hourly at minute 7. GitHub notes that scheduled workflows may start late under load and automatically disables scheduled workflows in public repositories after about 60 days without repository activity; use the manual trigger to refresh on demand, and resume the schedule in Actions if GitHub has disabled it. [GitHub scheduled-workflow behavior](https://docs.github.com/en/actions/how-tos/troubleshoot-workflows).

### Streamlit Community Cloud

1. Choose **Create app** in Streamlit Community Cloud.
2. Select repository `raiyan-mahmud-git/dhaka-pm25-forecaster`, the branch containing the app, and entry point `streamlit_app.py` at the repository root.
3. In Advanced settings, choose Python `3.14` for this app; it matches `.python-version` and the version selected for deployment.
4. Leave `LIVE_PM25_CSV_URL` and `OPENMETEO_FALLBACK_URL` unset for the default setup. The live model uses Open-Meteo weather forecast variables and needs no API key for non-commercial use. Optional current CAMS PM display also needs no token. Confirm the deployment complies with Open-Meteo's terms and displays attribution.
5. Do not re-enable the retired AirNow workflow; it does not update the app's live input.

The screenshot above shows an example forecast-page state. It does not prove the external feeds are currently available at the time you view this README.
