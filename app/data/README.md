# Derived app data

The repository includes small, derived CSVs for History Explorer and the
measured demo sample. They are derived from CAMS-BD Darussalam observations and
licensed under CC BY 4.0 with the attribution in the project README.

To regenerate them, prepare the local CAMS-BD source and processed data, then
run `python -m src.data.make_app_data`.

Raw and processed datasets are not committed. `recent_pm25.csv` contains live
feed state and remains gitignored; the workflow publishes that file only on the
`live-data` orphan branch.
