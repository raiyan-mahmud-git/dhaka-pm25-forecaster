# Dhaka PM2.5 Outlook (24h & 48h)

An end-to-end machine-learning project that forecasts hourly **PM₂.₅ (µg/m³)** in Dhaka 24 and 48 hours ahead, then summarizes each target calendar day and its four six-hour day parts with uncertainty ranges.

## Live app: https://dhaka-air-forecast.streamlit.app

If Streamlit has paused the app after inactivity, click **“Yes, get this app back up!”** on the app page and wait for it to wake.

## Results summary

On the 2024 test, the 24h daily-mean outlook beat the seasonal-mean baseline at the tested 01:00 and 15:00 visit-time weather mixes: MAE was 19.86 vs 23.76 µg/m³ (paired 95% CI for the difference: −6.81 to −1.14) at 01:00, and 20.13 vs 23.76 (−6.73 to −0.81) at 15:00. This result is for that hindcast year; 2023 validation did not show significant improvement at either tested time. The 48h card shows the seasonal average because the backtest did not demonstrate improvement.

Since late December 2026, the project has logged every forecast it issues and scores it against nearby monitors; scored results appear on Model Performance after at least 30 scored days, and claims remain unchanged until the ledger has 60+ scored days.

## How it works

1. Open-Meteo forecast weather and calendar features feed the live weather/calendar-only model.
2. The model estimates hourly Darussalam PM₂.₅ one day ahead; current measured PM₂.₅ is not an input.
3. The app combines 24 hourly estimates into a daily mean and four Asia/Dhaka day parts.
4. The daily mean includes a conformal likely range calibrated to about 80% coverage.
5. Stale or unavailable weather uses a labeled seasonal baseline; the 48h view also shows the seasonal average.

## Limitations

- Forecast skill depends on weather forecast quality. The standalone day-1 proxy showed no improvement; the 2023 visit-time mix CIs include zero.
- The 24h daily-mean gate passed on the 2024 test only. The 48h model has no demonstrated improvement over the seasonal average.
- The model was validated on the 2024 hindcast. There is no measured check at the Darussalam station after 2024 and no comparison with CAMS's own operational forecast. Nearby low-cost monitors in 2026 provide a rough check at different sites only.
- Less reliable in October: limited evidence (13 of 17 October days covered in 2024; one 2026 point estimate from 2 monitors).
- Training truth comes from the Darussalam station. Nearby OpenAQ monitors are different sites and do not overlap Darussalam's 2023–2024 record.
- The live dashboard uses modeled weather. Its outlook is not a live local PM₂.₅ measurement, official AQI, or a safe/unsafe verdict.

## Data sources and attribution

| Role | Source | Type and notes |
|---|---|---|
| Training target and historical measured-input model | CAMS-BD, Department of Environment, Bangladesh, Darussalam station, Mirpur, Dhaka | Measured ground-station data, hourly 2012-11-01 through 2025-01-01 (Asia/Dhaka hour-ending); 86,974 of 106,656 valid PM₂.₅ hours (81.5%). |
| Live forecast inputs | [Open-Meteo Weather Forecast API](https://open-meteo.com/en/docs) | Modeled weather and calendar inputs; no PM₂.₅ inputs in deployed live models. |
| Historical weather features | [Open-Meteo Archive API](https://open-meteo.com/en/docs/historical-weather-api), default Best Match | Modeled values, not explicit ERA5-only. Legacy feature/cache names use `era5_*`. |
| Historical Embassy comparison | Open-Meteo Previous Runs / Historical Forecast APIs and AirNow US Embassy Dhaka `DK1010001` archive | Historical only; Embassy transmission halted in March 2025. |
| Optional CAMS display and earlier feature experiments | Open-Meteo CAMS Global; Rahman et al. (2026), [Mendeley Data](https://data.mendeley.com/datasets/htz4fhttr4/1) | Modeled PM₂.₅, display-only in the app; district-area weighted CAMS series is not a monitor reading. |

CAMS-BD attribution: Ansari, Nafis Wadud; Rafi, Abid Hasan, *CAMS-BD: Hourly Air Quality and Meteorological Measurements Dataset*, [Mendeley Data DOI 10.17632/hwmzyh5w4w.1](https://data.mendeley.com/datasets/hwmzyh5w4w/1), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CAMS district dataset used in earlier experiments is also CC BY 4.0. Open-Meteo attribution and terms apply; its free API is for non-commercial use. AirNow data are from the U.S. EPA / U.S. Department of State. Raw source datasets are not committed; the small derived history/demo files are included with attribution.

Project code is licensed under the [MIT License](LICENSE). Data are not included as part of that code license; their source licenses and terms apply.

## Run it locally

Use Python 3.14, which matches `.python-version` and the app deployment selection:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

For tests, install `requirements-dev.txt` and run `python -m pytest -q`. Training and data preparation use `requirements-train.txt`; their commands and reports are described in the detailed sections below.

<details>
<summary>Reproduce data preparation and training</summary>

Install the training stack with `python -m pip install -r requirements-train.txt`, download `CAMS-BD.zip` from Mendeley Data, and extract its four `.xlsx` files into `data/raw/CAMS-BD/`. Raw and processed data are gitignored.

```bash
python -m src.data.clean_cams
python -m src.data.fetch_openmeteo
python -m src.data.prepare_dataset
python -m src.models.train
python -m src.models.error_analysis
```

The final command updates model metrics and generates diagnostic figures. The results in this README use cached Open-Meteo downloads made on 6 Dec 2026; later archive downloads may differ slightly.

</details>

<details>
<summary>Deploy your own copy (optional)</summary>

### Streamlit Community Cloud

1. Choose **Create app** in Streamlit Community Cloud.
2. Select this repository, the branch containing the app, and root entry point `streamlit_app.py`.
3. In Advanced settings, choose Python `3.14` to match `.python-version`.
4. The public, non-commercial Open-Meteo weather and CAMS Global requests need no API key. Follow [Open-Meteo's terms](https://open-meteo.com/en/terms), including its non-commercial restriction for the free API, and retain Open-Meteo/CAMS attribution.

<details>
<summary>Optional GitHub weather fallback</summary>

The app works without this workflow: it first requests Open-Meteo directly and uses the seasonal baseline if weather is unavailable or stale. The scheduled fallback is currently **enabled in this repository**; check the [Actions page](https://github.com/raiyan-mahmud-git/dhaka-pm25-forecaster/actions) for recent run status. It publishes a small timestamped `weather.json` to the `live-data` branch, which the app can use when the direct request fails. Fallback runs are often several hours apart, so the app treats snapshots older than 2 hours as stale.

To enable it in your own copy, keep `.github/workflows/publish-weather-fallback.yml` on the default branch. In **Settings → Actions → General**, allow GitHub Actions and set workflow permissions to **Read and write permissions**; the workflow limits its token to `contents: write`. Run it manually from **Actions → Publish Open-Meteo weather fallback → Run workflow**. A healthy run completes successfully and logs `Published <n> weather hours`.

GitHub scheduled runs may start late under load and may be paused after about 60 days without repository activity. Use the manual trigger when needed; resume the schedule in Actions if GitHub has paused it. See [GitHub scheduled-workflow behavior](https://docs.github.com/en/actions/how-tos/troubleshoot-workflows).

</details>

<details>
<summary>Optional operational forecast ledger</summary>

Each 01:00 and 15:00 Asia/Dhaka slot has three scheduled triggers within about an hour. GitHub has started scheduled runs several hours late. The schedule that fired determines the slot, and `issue_delay_hours` records the delay from its nominal time. The first successful run for a slot wins; later runs skip issuance.

Issuing can try up to three fresh runners because Open-Meteo's free tier may return HTTP 429 on shared GitHub IPs. The ledger records `issued`, `stale`, `weather_failed`, and `inference_failed` statuses. A snapshot older than two hours is flagged `snapshot_aged` when accepted in the final attempt. Manual rows are excluded from analysis. Scoring runs daily, and monitor-days with too few hours are retried for up to 5 days.

Headline analysis uses forecasts issued within 3 hours of the nominal slot. Separate results cover delays of over 3 through 8 hours and over 8 hours. Forecasts issued after the target day started are excluded, and slots without an eligible issued forecast are counted as missed. The workflows append forecast rows and per-monitor daily aggregates to the orphan `ledger` branch. The app reads those public CSVs without an API key. You can set `FORECAST_LEDGER_BASE_URL` in Streamlit Secrets to read a different ledger location.

To enable scoring, add `OPENAQ_API_KEY` under **Settings → Secrets and variables → Actions → New repository secret**. The secret is passed only to the scoring job; do not add it to source, logs, or the ledger branch. The key is not needed for the app or issuing workflow. The workflow repository guard currently permits only `raiyan-mahmud-git/dhaka-pm25-forecaster`; a copy in another repository must update that guard before its workflows can run. OpenAQ readings are daily averages for nearby monitors at different sites, and AirGradient-provider devices are low-cost indicative sensors. The ledger stores no raw hourly readings; provider and licence details are recorded on the branch.

GitHub may start scheduled runs late and may pause them after about 60 days without repository activity. Check Actions for run status and use **Run workflow** to backfill only the target run you choose; the ledger does not fabricate missed forecasts.

</details>

</details>

## Detailed results and project notes

### Historical Station-Input Set A Results (2024 Test; Not the Deployed Live Model)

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

For the daily-mean 80% ranges, 2024 winter coverage was about 91–94% at 24h and 96–97% at 48h across the two tested visit times, so winter ranges are wider than needed for an 80% target. **Less reliable in October: limited evidence (13 of 17 October days covered in 2024; one 2026 point estimate from 2 monitors).** In the 2024 hindcast the 24h hourly interval covered 66.8% of target hours; October is a single-year observation with a small daily sample. The 2026 Smart Air comparison covered 31 days; its +1.05 µg/m³ 24h model-minus-seasonal MAE difference is a point estimate, not a confidence interval. The forecast cards show this limited-evidence note on October target dates. See the full seasonal table in the operational validation report.

The `is_weekend` feature is a Friday-to-Sunday flag (`dayofweek >= 4`). Bangladesh’s weekend is Friday–Saturday, so Sunday is also flagged by the current feature. Per the no-retrain constraint, this turn records the mismatch without changing the trained feature encoding.

---

### Data Quality Issues Found & Fixed

1. **Swapped `DD/MM` vs `MM/DD` Excel dates (`2012-2021.xlsx`):** Multi-day blocks in 2017–2018 and isolated rows in 2013 had month and day swapped (placing winter spikes into summer). Fixed with a 2-state chronological Viterbi dynamic program (`1,321` Darussalam timestamps corrected; duplicates dropped from `1,130` to `1`).
2. **2021 Excel serial datetimes (`Time = None`):** 2021 stored full fractional Excel serial datetimes in `Date` with `Time` left blank; parsing those recovered `3,527` valid PM2.5 hours in Jul–Dec 2021.
3. **Broken station rain sensor & patchy station weather:** Station `rain` had `95.9%` nonzero readings (`11,389` flatline hours) and `100%` missingness in 2020–2022 vs `2.2%` in 2024; station wind was `48–100%` missing in 2020/2023/2024. Replaced all weather inputs with **Open-Meteo Archive default Best Match** (`0.0%` missing). The saved `era5_*` field names are legacy.
4. **Missing 2023 archived-forecast variables & Set B optimism:** Open-Meteo's Previous Runs API lacked 5 of 6 weather variables (`rh`, `ws`, `wd`, `precip`, `pressure`) in 2023 and had a `+2.2 °C` temperature warm bias, exposing that `Set B`'s apparent advantage over `Set A` relied on retrospective Open-Meteo Archive default Best Match rather than realistic operational forecasts.

---

### Key Diagnostic Figures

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

### Streamlit dashboard

The app has Forecast, History Explorer, Model Performance, and About / Data pages. Model Performance includes an Operational record section for ledger results. It includes a dark-mode option. The optional CAMS estimate appears on About / Data and is display-only; older measured-input models remain available for historical analysis. The Streamlit dashboard was contributed by [@4-22](https://github.com/4-22).

![Forecast page preview showing the daily outlook, likely range, day-part summaries, and seasonal-average fallback for the 48-hour horizon](docs/screenshots/forecast-demo.png)

*Example dashboard view captured on 13 Dec 2026. Forecast values are model estimates for the dates shown.*
