# Derived app data

The repository includes small, derived CSVs for History Explorer, a measured
demo sample, and modeled weather aligned to that sample. The PM2.5 files are
derived from CAMS-BD Darussalam observations and licensed under CC BY 4.0 with
the attribution in the project README. The weather file is Open-Meteo Archive API
default Best Match data (the `era5_*` column names are legacy)
from Open-Meteo, with attribution and terms described in the project README.

To regenerate them, prepare the local CAMS-BD and Open-Meteo Archive Best Match processed data,
then run `python -m src.data.make_app_data`.

Raw and processed datasets are not committed. `recent_pm25.csv` contains live
feed state and remains gitignored; the workflow publishes that file only on the
`live-data` orphan branch.
