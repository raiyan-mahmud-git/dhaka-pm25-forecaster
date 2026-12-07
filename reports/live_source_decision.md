# Live PM2.5 source decision

Assessment date: 2026-12-07. This is a source feasibility check, not a change to model training or GitHub Actions. No workflow was run, enabled, disabled, or pushed. The WAQI credential was used only for a few live reads and is intentionally absent from this report and the repository.

## Decision

Keep the app in clearly labeled replay/demo mode for now. AirNowTech is historical-only. WAQI has nearby measured stations, but the API returns AQI rather than a verified concentration and its terms prohibit redistribution as cached or archived API data; those issues block storing the hourly history required by the deployed Set A models. The Mendeley Dhaka-district CAMS/ERA5 dataset is now available for historical use, but its raw series worsens deployed-model test MAE and a train-only correction does not fully close the gap. Do not silently feed either source into a forecast labeled as a Darussalam measurement.

The next measured-source candidate is WAQI's NIMCO monitor near Darussalam, contingent on written confirmation that the intended polling/history use is permitted and an independent validation of its AQI-to-concentration conversion. Until that is resolved, the best fallback is replay/demo mode. Open-Meteo may be offered as a separate, explicitly modeled air-quality display; its values should not be described as observed or scored as the current deployed forecast.

## Options at a glance

| Option | Type | Key | Useful history | 2024 deployed-model test MAE | Main failure modes / decision |
|---|---|---:|---|---:|---|
| AirNowTech Embassy `DK1010001` | Measured, Baridhara | No | Historical hourly archive; no current transmission | Prior raw Embassy-input result: 24h MAE increased by `+1.39 µg/m³` on the earlier two 14-day comparison windows. Not comparable to the full-year rows below. | Transmission stopped; archive probe found no later data after the March 2025 boundary. Historical only. |
| WAQI / aqicn, DoE and NIMCO Dhaka monitors | Measured station AQI | Yes | Current values; API does not provide the 48–168-hour series needed by this model | Not available: no 2024 history, no concentration series, and no independent AQI inversion check. | `iaqi.pm25` is an AQI sub-index, not µg/m³. Terms prohibit redistributing API data as cached/archived data; ask WAQI about keeping the rolling model history before integrating. |
| Mendeley CAMS/ERA5 hourly core, Dhaka district | Modeled, district-area-weighted estimate | No | Hourly 2015–2025 | On identical 2024 rows: 24h raw `42.26`, corrected `37.41` vs measured-input `32.72`; 48h raw `38.59`, corrected `35.85` vs `34.81`. | Train-only OLS correction improves raw source but remains worse. Area estimate is not a monitor or point value at Darussalam. |
| Open-Meteo Air Quality API, CAMS Global | Modeled grid estimate | No for free non-commercial use | Recent hourly values; query returned 48/48 hourly values for Dec 5–6, 2026 | Earlier substitute test: 24h `41.26` vs observed-input `32.72`; 48h `38.59` vs `34.81`. | Separate grid product and not proven identical to Mendeley; use as a clearly modeled display, not an equivalent measured input. |
| Replay/demo | Historical or clearly synthetic | No | Existing project history/demo artifacts | Not a live-source score | No live claim; safest current app behavior while replacement work remains open. |

The deployed-model MAEs are one-year, held-out test comparisons using the same rows as the existing measured-input scores. No model was retrained. AirNow's earlier `+1.39` result used two 14-day windows and is not comparable to the full-year scores.

## AirNowTech verification

The State Department halted transmission of Embassy air-quality data on March 4, 2025, citing funding constraints; contemporaneous reporting said transmission could resume if funding returned ([Associated Press](https://apnews.com/article/8270927bbd0f166238243ac9d14bce03), [CBS News](https://www.cbsnews.com/news/state-department-stops-reporting-air-quality-levels/)). That establishes the program-level halt but not the last timestamp in the public archive.

I probed archived `HourlyData_YYYYMMDDHH.dat` files backward in coarse steps and then around the boundary. The latest `DK1010001` PM2.5 row found was `2025-03-24 12:00`, value `84 µg/m³`, in the 12:00 archive snapshot. Files checked for every hour on March 24–26 had Embassy PM2.5 only through March 24 at 12:00; daily 12:00 snapshots from March 25 through April 15 had no Embassy PM2.5 rows. The result is the **last row found by these probes**, not an exhaustive download of every later archive file. It is enough to treat the source as non-operational; the app and hourly updater must not interpret absent post-halt rows as valid clean-air readings.

## Direct Mendeley CAMS/ERA5 evaluation

The supplied `dhaka_hourly_core_2015_2025.parquet` is the Dhaka Division CAMS/ERA5 hourly core from the CC BY 4.0 Mendeley dataset ([dataset record](https://data.mendeley.com/datasets/htz4fhttr4/1), [NLM catalog record](https://datasetcatalog.nlm.nih.gov/dataset?q=0003364575)). It has 1,197,144 rows across 13 districts from July 2015 through December 2025. Dhaka district has 92,088 hourly rows, 91,269 valid PM2.5 values, and 819 initial hours flagged pending-source-data. The rows are explicitly model-derived (`CAMS forecast + ERA5 reanalysis`) and district-area-weighted, not official monitor readings. Dhaka is the closest spatial unit the dataset supplies for Darussalam; it is not a point series sampled at Darussalam.

`datetime_utc` is UTC and `datetime_bdt` carries `+06:00`; the first Dhaka row is 2015-07-01 00:00 UTC / 06:00 BDT. The project’s Darussalam target index is local hour-ending. To establish a consistent model input, I compared `Darussalam[t]` with `CAMS[t−k]` for integer `k` from −3 to +3. Here positive `k` means use an earlier CAMS timestamp. I selected `k=2` from training overlap only (maximum train correlation); the maximum in 2023 and 2024 was instead `k=1`, so the one-hour instability is a real timestamp-alignment limitation. No held-out year was used to select the backtest alignment.

| Lag `k` | −3h | −2h | −1h | 0h | +1h | +2h | +3h |
|---:|---:|---:|---:|---:|---:|---:|---:|
| Train correlation (2015–2022) | 0.4847 | 0.5088 | 0.5324 | 0.5530 | 0.5668 | **0.5711** | 0.5620 |
| 2023 correlation | 0.6371 | 0.6593 | 0.6784 | 0.6920 | **0.6967** | 0.6915 | 0.6752 |
| 2024 correlation | 0.6404 | 0.6599 | 0.6762 | 0.6863 | **0.6887** | 0.6832 | 0.6687 |

Using the train-selected `k=2` alignment, raw series performance and bias by Bangladesh season were:

| Year / season | N | Bias (CAMS − Darussalam), µg/m³ | Series MAE, µg/m³ | Pearson r |
|---|---:|---:|---:|---:|
| 2023 overall | 8,114 | −60.25 | 61.67 | 0.692 |
| Winter | 2,667 | −111.06 | 112.19 | 0.574 |
| Pre-Monsoon | 2,088 | −56.08 | 58.27 | 0.579 |
| Monsoon | 2,651 | −21.17 | 22.29 | 0.615 |
| Post-Monsoon | 708 | −33.28 | 34.68 | 0.686 |
| 2024 overall | 7,261 | −55.76 | 57.77 | 0.683 |
| Winter | 2,396 | −97.11 | 100.82 | 0.443 |
| Pre-Monsoon | 1,787 | −48.88 | 50.29 | 0.461 |
| Monsoon | 2,569 | −23.69 | 24.62 | 0.397 |
| Post-Monsoon | 509 | −47.10 | 48.72 | 0.483 |

For high hours in 2023 (`Darussalam ≥150 µg/m³`, `N=1,829`), Darussalam averaged `246.32`, while CAMS averaged `76.99 µg/m³` (ratio `0.313`). Only `3.9%` of those hours remained at or above `150 µg/m³` in raw CAMS. This low high-pollution response is the main model-input risk.

### Train-only concentration correction

I fit ordinary least squares on valid matched training rows from 2015-07-01 through 2022-12-29 (`N=49,772`), using `Darussalam PM2.5 = intercept + slope × CAMS PM2.5`. The fitted equation is `41.123 + 0.7298 × CAMS`. Training MAE changed from `44.56` to `44.33 µg/m³`, so even the in-sample gain is small.

| Evaluation year | Raw series MAE | Raw bias | Corrected MAE | Corrected bias |
|---|---:|---:|---:|---:|
| 2023 validation | 61.67 | −60.25 | 51.01 | −31.31 |
| 2024 test | 57.77 | −55.76 | 45.45 | −26.29 |

The correction reduces average error but leaves substantial winter underprediction and is only a single global linear mapping. The train-only rule is respected; 2023 was not used to refit it.

I scored the deployed Set A point models on the exact 2024 common rows used for the existing measured-input metrics. Inputs use the train-selected `k=2` lag and the same PM-only substitution: CAMS-derived values replace measured-PM lag and rolling features while the trained models, targets, ERA5 weather features, and timestamps stay fixed. The correction equation above is applied to the CAMS series for the corrected condition.

| Horizon | PM input | Season | N | MAE (µg/m³) | Within 1 category | F1 ≥55.5 |
|---:|---|---|---:|---:|---:|---:|
| 24h | Measured Darussalam | Overall | 6,401 | 32.72 | 94.17% | 0.861 |
| 24h | Measured Darussalam | Winter | 2,154 | 53.07 | 94.94% | 0.955 |
| 24h | Measured Darussalam | Pre-Monsoon | 1,484 | 30.11 | 94.07% | 0.828 |
| 24h | Measured Darussalam | Monsoon | 2,370 | 13.87 | 94.43% | 0.299 |
| 24h | Measured Darussalam | Post-Monsoon | 393 | 44.69 | 88.80% | 0.839 |
| 24h | Raw CAMS | Overall | 6,401 | 42.26 | 87.19% | 0.788 |
| 24h | Raw CAMS | Winter | 2,154 | 69.69 | 88.21% | 0.951 |
| 24h | Raw CAMS | Pre-Monsoon | 1,484 | 38.57 | 85.98% | 0.578 |
| 24h | Raw CAMS | Monsoon | 2,370 | 18.21 | 87.22% | 0.079 |
| 24h | Raw CAMS | Post-Monsoon | 393 | 50.87 | 86.01% | 0.725 |
| 24h | Corrected CAMS | Overall | 6,401 | 37.41 | 92.95% | 0.858 |
| 24h | Corrected CAMS | Winter | 2,154 | 64.33 | 91.41% | 0.951 |
| 24h | Corrected CAMS | Pre-Monsoon | 1,484 | 30.20 | 92.72% | 0.846 |
| 24h | Corrected CAMS | Monsoon | 2,370 | 16.52 | 95.23% | 0.363 |
| 24h | Corrected CAMS | Post-Monsoon | 393 | 43.12 | 88.55% | 0.868 |
| 48h | Measured Darussalam | Overall | 6,095 | 34.81 | 92.70% | 0.841 |
| 48h | Measured Darussalam | Winter | 2,073 | 57.59 | 93.05% | 0.951 |
| 48h | Measured Darussalam | Pre-Monsoon | 1,403 | 30.92 | 91.59% | 0.792 |
| 48h | Measured Darussalam | Monsoon | 2,306 | 14.55 | 93.37% | 0.219 |
| 48h | Measured Darussalam | Post-Monsoon | 313 | 50.73 | 90.42% | 0.774 |
| 48h | Raw CAMS | Overall | 6,095 | 38.59 | 89.35% | 0.786 |
| 48h | Raw CAMS | Winter | 2,073 | 60.85 | 92.81% | 0.952 |
| 48h | Raw CAMS | Pre-Monsoon | 1,403 | 37.32 | 87.53% | 0.547 |
| 48h | Raw CAMS | Monsoon | 2,306 | 17.44 | 87.29% | 0.010 |
| 48h | Raw CAMS | Post-Monsoon | 313 | 52.72 | 89.78% | 0.813 |
| 48h | Corrected CAMS | Overall | 6,095 | 35.85 | 93.96% | 0.840 |
| 48h | Corrected CAMS | Winter | 2,073 | 60.73 | 93.29% | 0.948 |
| 48h | Corrected CAMS | Pre-Monsoon | 1,403 | 30.64 | 92.23% | 0.771 |
| 48h | Corrected CAMS | Monsoon | 2,306 | 15.08 | 96.31% | 0.328 |
| 48h | Corrected CAMS | Post-Monsoon | 313 | 47.48 | 88.82% | 0.855 |

The corrected Mendeley series improves the raw-source model result by `4.85 µg/m³` at 24h and `2.74 µg/m³` at 48h, but remains worse than the measured-input model by `4.69` and `1.04 µg/m³`, respectively. The winter gap remains large. F1 and within-category changes are shown by season above; overall correction recovers most of the 24h F1 and slightly lowers 48h F1 relative to the measured source.

### Open-Meteo Air Quality API availability

On 2026-12-07, one request for Darussalam coordinates with `domains=cams_global`, `past_days=2`, and `forecast_days=0` returned 48 of 48 hourly PM2.5 values for Dec 5–6. The grid cell was `23.800003, 90.399994` and timestamps were `Asia/Dhaka`. It serves CAMS Global grid estimates; that is not established as the same series as this Mendeley file, whose Dhaka rows are ADM2 fractional-area-weighted and combine CAMS forecast with ERA5 reanalysis. Open-Meteo API data is CC BY 4.0 and its free tier is non-commercial ([API docs](https://open-meteo.com/en/docs/air-quality-api), [licence](https://open-meteo.com/en/license), [terms](https://open-meteo.com/en/terms)).

## WAQI / aqicn station check

The WAQI map-bounds query returned Dhaka monitors when the coordinates were passed in north-west to south-east order. “Darussalam” was not itself a returned station name, but the closest useful entry was **National Institute of Mass Communication (NIMCO)** at `23.780775, 90.355410`, roughly `0.6 km` from the Darussalam coordinates used above. This is in the Mirpur area. Other returned monitors included:

| Station | WAQI station id | Coordinates | Latest update returned | `aqi` / `iaqi.pm25` |
|---|---:|---|---|---:|
| Department of Environment | `-538612` | `23.777394, 90.372603` | `2026-12-07 20:00 +06:00` | `214 / 214` |
| National Institute of Mass Communication (NIMCO) | `-538615` | `23.780775, 90.355410` | `2026-12-07 20:00 +06:00` | `372 / 372` |
| Bangladesh Agricultural Research Council | `-538609` | `23.759410, 90.388679` | `2026-12-07 20:00 +06:00` | `246 / 246` |

The feed timestamp carries Bangladesh's `+06:00` offset. At these stations `iaqi.pm25.v` equaled the station's reported overall AQI. That is consistent with PM2.5 being the dominant pollutant; the field is an AQI sub-index on the WAQI scale, **not a concentration in µg/m³**. WAQI describes its JSON API as returning individual pollutant AQIs; current API results do not provide the raw concentration needed for a direct inverse check ([API documentation](https://aqicn.org/api/)).

To show how much the breakpoint choice changes an inversion, these AQIs would map approximately as follows under linear interpolation: AQI `214` → `138.6 µg/m³` with EPA's 2024 breakpoints, versus `163.6` under the pre-2024 table; `372` → `261.1` versus `322.1`; `246` → `170.9` versus `195.9`. **These are alternative mathematical inversions, not verified station concentrations.** Since the WAQI feed contains no matching raw concentration, no observed inversion error can be calculated and there is no evidence here to choose which breakpoint version matches DoE's source data. The EPA 2024 PM2.5 breakpoints changed the Good/Moderate boundary and upper ranges ([EPA comparison](https://www.epa.gov/system/files/documents/2024-02/pm-naaqs-air-quality-index-fact-sheet.pdf#page=2)).

WAQI's terms say API use is free with a valid key and subject to quotas; the English API page says 1,000 requests/second, while a localized terms page states 1,000/minute with a burst of 60. Do not rely on the higher figure; a low-frequency poll is enough for evaluation. Terms also say API data may not be sold, used in paid apps/services, or redistributed as cached/archived data; attribution to WAQI and the originating EPA is mandatory, and public for-profit use needs an agreement. The data is unvalidated and can be amended without notice ([English terms](https://aqicn.org/api/), [localized terms](https://aqicn.org/api/tos/pt/)). Because this app's model needs a rolling history, ask WAQI explicitly whether storing and using that history is permitted before implementation.

## What remains unresolved

- Open-Meteo CAMS Global is not proven to be the same series as the district-area-weighted Mendeley product; its own short recent-data availability check is separate from the historical Mendeley backtest.
- A matched WAQI AQI plus raw DoE PM2.5 concentration sample is needed to establish the source breakpoint and inversion error. WAQI's current feed cannot backtest on the 2024 test year.
- The GitHub Actions workflow remains defined in the repository and was not changed or run during this assessment. It should be disabled by the repository owner before relying on it, since its AirNow input is no longer live.
- The app currently contains a direct AirNow fallback. It must be switched to a validated replacement or clearly remain in replay/demo mode before a live deployment is claimed.
