# Archive Best Match vs explicitly selected ERA5

This comparison is read-only with respect to model artifacts. Raw downloaded responses remain in ignored `data/raw/openmeteo/`.
Difference = explicit ERA5 minus Archive default Best Match on identical local hour-ending timestamps. Values are not a controlled model-only comparison: explicit ERA5 uses a different response grid (23.75, 90.25), while Best Match may select/blend products at another grid. Wind direction uses circular difference and correlation.
The training columns `era5_*` and processed cache name are legacy names for Best Match. The cached source response did not preserve its selected model identity, so this audit can locate a change in series but cannot name the exact Best Match product switch.
A clear series break begins in 2017: wind speed, wind direction, precipitation, and surface pressure are identical to explicit ERA5 through 2016, then differ from 2017 onward. Temperature and humidity differ earlier as well, consistent with the distinct grids/products. This supports a Best Match product/model transition around 2017, but does not prove which product changed.

## Weather comparison by year

### Temperature (°C)

| Year | Hours | Mean difference | MAE | Correlation |
|---:|---:|---:|---:|---:|
| 2012 | 1,511 | -0.157 | 1.438 | 0.923 |
| 2013 | 8,760 | +0.615 | 1.352 | 0.962 |
| 2014 | 8,760 | +0.371 | 1.204 | 0.968 |
| 2015 | 8,760 | +0.602 | 1.230 | 0.964 |
| 2016 | 8,784 | +0.654 | 1.228 | 0.966 |
| 2017 | 8,760 | +0.697 | 1.234 | 0.961 |
| 2018 | 8,760 | +0.619 | 1.272 | 0.960 |
| 2019 | 8,760 | +0.811 | 1.310 | 0.964 |
| 2020 | 8,784 | +0.491 | 1.209 | 0.964 |
| 2021 | 8,760 | +0.518 | 1.203 | 0.963 |
| 2022 | 8,760 | +0.823 | 1.269 | 0.966 |
| 2023 | 8,760 | +0.602 | 1.320 | 0.955 |
| 2024 | 8,784 | +0.451 | 1.410 | 0.954 |

### Relative humidity (%)

| Year | Hours | Mean difference | MAE | Correlation |
|---:|---:|---:|---:|---:|
| 2012 | 1,511 | +4.930 | 6.657 | 0.886 |
| 2013 | 8,760 | +1.933 | 5.332 | 0.910 |
| 2014 | 8,760 | +2.533 | 5.079 | 0.912 |
| 2015 | 8,760 | +1.416 | 4.937 | 0.905 |
| 2016 | 8,784 | +1.168 | 4.643 | 0.903 |
| 2017 | 8,760 | +1.333 | 5.237 | 0.869 |
| 2018 | 8,760 | +2.339 | 5.665 | 0.866 |
| 2019 | 8,760 | +1.529 | 5.294 | 0.885 |
| 2020 | 8,784 | +2.572 | 5.981 | 0.870 |
| 2021 | 8,760 | +3.149 | 6.496 | 0.868 |
| 2022 | 8,760 | +1.672 | 5.233 | 0.872 |
| 2023 | 8,760 | +3.144 | 6.150 | 0.874 |
| 2024 | 8,784 | +4.334 | 6.728 | 0.877 |

### Wind speed (m/s)

| Year | Hours | Mean difference | MAE | Correlation |
|---:|---:|---:|---:|---:|
| 2012 | 1,511 | +0.000 | 0.000 | 1.000 |
| 2013 | 8,760 | +0.000 | 0.000 | 1.000 |
| 2014 | 8,760 | +0.000 | 0.000 | 1.000 |
| 2015 | 8,760 | +0.000 | 0.000 | 1.000 |
| 2016 | 8,784 | +0.000 | 0.000 | 1.000 |
| 2017 | 8,760 | -0.164 | 0.548 | 0.831 |
| 2018 | 8,760 | -0.154 | 0.511 | 0.831 |
| 2019 | 8,760 | -0.152 | 0.525 | 0.862 |
| 2020 | 8,784 | -0.190 | 0.533 | 0.866 |
| 2021 | 8,760 | -0.158 | 0.531 | 0.833 |
| 2022 | 8,760 | -0.150 | 0.530 | 0.854 |
| 2023 | 8,760 | -0.154 | 0.545 | 0.834 |
| 2024 | 8,784 | -0.063 | 0.574 | 0.854 |

### Wind direction (degrees)

| Year | Hours | Mean difference | MAE | Correlation |
|---:|---:|---:|---:|---:|
| 2012 | 1,511 | +0.000 | 0.000 | 1.000 |
| 2013 | 8,760 | +0.000 | 0.000 | 1.000 |
| 2014 | 8,760 | +0.000 | 0.000 | 1.000 |
| 2015 | 8,760 | +0.000 | 0.000 | 1.000 |
| 2016 | 8,784 | +0.000 | 0.000 | 1.000 |
| 2017 | 8,760 | -2.634 | 21.615 | 0.790 |
| 2018 | 8,760 | -2.692 | 22.920 | 0.720 |
| 2019 | 8,760 | -4.269 | 23.692 | 0.611 |
| 2020 | 8,784 | -2.241 | 24.240 | 0.628 |
| 2021 | 8,760 | -2.348 | 24.751 | 0.601 |
| 2022 | 8,760 | -2.964 | 20.728 | 0.805 |
| 2023 | 8,760 | +0.078 | 23.705 | 0.795 |
| 2024 | 8,784 | -1.756 | 25.160 | 0.765 |

### Precipitation (mm)

| Year | Hours | Mean difference | MAE | Correlation |
|---:|---:|---:|---:|---:|
| 2012 | 1,511 | +0.000 | 0.000 | 1.000 |
| 2013 | 8,760 | +0.000 | 0.000 | 1.000 |
| 2014 | 8,760 | +0.000 | 0.000 | 1.000 |
| 2015 | 8,760 | +0.000 | 0.000 | 1.000 |
| 2016 | 8,784 | +0.000 | 0.000 | 1.000 |
| 2017 | 8,760 | -0.031 | 0.378 | 0.282 |
| 2018 | 8,760 | -0.002 | 0.252 | 0.285 |
| 2019 | 8,760 | +0.004 | 0.248 | 0.232 |
| 2020 | 8,784 | -0.018 | 0.288 | 0.283 |
| 2021 | 8,760 | -0.005 | 0.268 | 0.315 |
| 2022 | 8,760 | -0.022 | 0.228 | 0.304 |
| 2023 | 8,760 | -0.013 | 0.272 | 0.241 |
| 2024 | 8,784 | -0.003 | 0.264 | 0.399 |

### Surface pressure (hPa)

| Year | Hours | Mean difference | MAE | Correlation |
|---:|---:|---:|---:|---:|
| 2012 | 1,511 | +0.000 | 0.000 | 1.000 |
| 2013 | 8,760 | +0.005 | 0.007 | 1.000 |
| 2014 | 8,760 | +0.003 | 0.005 | 1.000 |
| 2015 | 8,760 | +0.004 | 0.004 | 1.000 |
| 2016 | 8,784 | +0.005 | 0.006 | 1.000 |
| 2017 | 8,760 | +0.427 | 0.481 | 0.997 |
| 2018 | 8,760 | +0.423 | 0.467 | 0.997 |
| 2019 | 8,760 | +0.368 | 0.441 | 0.997 |
| 2020 | 8,784 | +0.399 | 0.452 | 0.997 |
| 2021 | 8,760 | +0.372 | 0.428 | 0.997 |
| 2022 | 8,760 | +0.435 | 0.484 | 0.996 |
| 2023 | 8,760 | +0.205 | 0.394 | 0.996 |
| 2024 | 8,784 | +0.078 | 0.408 | 0.997 |

## Existing live model hourly MAE by target year

Models were not retrained. Scores use stored models with the processed Best Match features; 2015–2022 rows are training-period/in-sample, 2023 is validation, and 2024 is test. Years before 2015 are outside the training period and are shown only as historical diagnostics.

There is no abrupt hourly MAE jump exactly at 2017: the 24h training-period mean was 27.11 µg/m³, with yearly values varying from 22.53 to 33.68; 48h averaged 27.93, varying from 23.13 to 34.22. Error is higher in the held-out years (24h: 39.21 in 2023 and 35.14 in 2024; 48h: 40.73 and 36.10). This is a general held-out-year degradation, not evidence that the 2017 weather-source break alone caused it.

| Horizon | Target year | Rows | MAE (µg/m³) | Bias (µg/m³) | Split |
|---:|---:|---:|---:|---:|---|
| 24h | 2012 | 1,331 | 42.69 | +13.43 | pre-training period |
| 24h | 2013 | 7,907 | 28.64 | +1.85 | pre-training period |
| 24h | 2014 | 7,796 | 28.46 | -3.58 | pre-training period |
| 24h | 2015 | 8,022 | 26.97 | +1.13 | training-period (in-sample) |
| 24h | 2016 | 5,901 | 23.50 | +2.20 | training-period (in-sample) |
| 24h | 2017 | 8,078 | 26.61 | +3.36 | training-period (in-sample) |
| 24h | 2018 | 7,397 | 28.12 | -3.76 | training-period (in-sample) |
| 24h | 2019 | 5,834 | 33.68 | +1.54 | training-period (in-sample) |
| 24h | 2020 | 7,836 | 26.65 | +3.84 | training-period (in-sample) |
| 24h | 2021 | 3,527 | 22.53 | -4.42 | training-period (in-sample) |
| 24h | 2022 | 7,898 | 28.82 | -7.03 | training-period (in-sample) |
| 24h | 2023 | 8,162 | 39.21 | -17.82 | validation |
| 24h | 2024 | 7,261 | 35.14 | -11.20 | test |
| 48h | 2012 | 1,307 | 43.77 | +11.43 | pre-training period |
| 48h | 2013 | 7,907 | 29.74 | +1.86 | pre-training period |
| 48h | 2014 | 7,796 | 30.13 | -3.52 | pre-training period |
| 48h | 2015 | 8,022 | 27.97 | +1.61 | training-period (in-sample) |
| 48h | 2016 | 5,901 | 24.66 | +2.21 | training-period (in-sample) |
| 48h | 2017 | 8,078 | 27.97 | +4.24 | training-period (in-sample) |
| 48h | 2018 | 7,397 | 29.00 | -4.37 | training-period (in-sample) |
| 48h | 2019 | 5,834 | 34.22 | +2.20 | training-period (in-sample) |
| 48h | 2020 | 7,836 | 26.97 | +3.13 | training-period (in-sample) |
| 48h | 2021 | 3,527 | 23.13 | -4.72 | training-period (in-sample) |
| 48h | 2022 | 7,898 | 29.53 | -7.32 | training-period (in-sample) |
| 48h | 2023 | 8,162 | 40.73 | -17.88 | validation |
| 48h | 2024 | 7,261 | 36.10 | -11.87 | test |
