from pathlib import Path

import pandas as pd

from app.pages import parse_published_readme_summary
from app import pages


def test_direct_weather_caption_omits_uninformative_age():
    caption = pages._weather_source_caption({
        "weather_source": "Open-Meteo Weather Forecast API", "weather_age_hours": 0.0,
    })
    assert "fetched just now" in caption
    assert "0.0 hours" not in caption


def test_snapshot_weather_caption_shows_measured_age():
    caption = pages._weather_source_caption({
        "weather_source": "GitHub live-data weather snapshot (Open-Meteo)",
        "weather_age_hours": 1.4,
    })
    assert "snapshot from 1.4 hours ago" in caption


def test_published_baseline_and_base_rates_are_read_from_readme():
    readme = Path(__file__).parents[1] / "README.md"
    summary = parse_published_readme_summary(readme.read_text(encoding="utf-8"))
    assert summary["base_rates"]["test"] == {"gt35_5": 79.7, "gt55_5": 59.9}
    assert summary["always_positive"]["24"] == {"f1_35_5": 87.9, "f1_55_5": 73.4}
    assert summary["always_positive"]["48"] == {"f1_35_5": 87.5, "f1_55_5": 72.8}


def test_openaq_monitor_labels_are_short_and_network_is_separate():
    assert pages._openaq_display_monitor("Mirpur-Tolarbag [DPHI-C2AHR Unit, JU (s3)]") == "Mirpur-Tolarbag"
    assert pages._openaq_network_label("Mirpur-Tolarbag [DPHI-C2AHR Unit, JU (s3)]", "AirGradient") == "AirGradient · DPHI-C2AHR"
    assert pages._openaq_display_monitor("Dhanmondi, Road No. 7 | Dhaka l Smart Air Bangladesh") == "Dhanmondi, Road No. 7"
    assert pages._openaq_network_label("Dhanmondi, Road No. 7 | Dhaka l Smart Air Bangladesh") == "Smart Air Bangladesh"


def test_openaq_spatial_table_uses_friendly_headers_and_numeric_columns(monkeypatch):
    from contextlib import nullcontext
    import pyarrow as pa

    frames = []
    class ColumnConfig:
        @staticmethod
        def NumberColumn(*args, **kwargs):
            return {"args": args, "kwargs": kwargs}
        TextColumn = NumberColumn

    class FakeStreamlit:
        column_config = ColumnConfig
        def __getattr__(self, name):
            if name == "expander":
                return lambda *args, **kwargs: nullcontext()
            if name in {"dataframe", "table", "data_editor"}:
                def capture(frame, *args, **kwargs):
                    pa.Table.from_pandas(frame, preserve_index=False)
                    frames.append(frame)
                return capture
            return lambda *args, **kwargs: None

    monkeypatch.setattr(pages, "st", FakeStreamlit())
    pages._render_openaq_comparison()
    pair_table = next(frame for frame in frames if "Monitor A mean on shared hours (µg/m³)" in frame.columns)
    assert "Network A" in pair_table and "Network B" in pair_table
    assert "DPHI-C2AHR Unit" not in " ".join(pair_table["Monitor A"].astype(str))
    assert pd.api.types.is_numeric_dtype(pair_table["Shared hours"])
    assert pd.api.types.is_numeric_dtype(pair_table["Monitor A mean on shared hours (µg/m³)"])
    assert pd.api.types.is_numeric_dtype(pair_table["A/B mean ratio"])


def test_openaq_page_handles_refreshed_old_and_missing_reports(monkeypatch, tmp_path):
    import json
    from contextlib import nullcontext

    class ColumnConfig:
        @staticmethod
        def NumberColumn(*args, **kwargs):
            return {"args": args, "kwargs": kwargs}
        TextColumn = NumberColumn

    class FakeStreamlit:
        column_config = ColumnConfig
        def __getattr__(self, name):
            if name == "expander":
                return lambda *args, **kwargs: nullcontext()
            return lambda *args, **kwargs: None

    monkeypatch.setattr(pages, "st", FakeStreamlit())
    monkeypatch.setattr(pages, "ROOT_DIR", tmp_path)
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    report_path = report_dir / "openaq_comparison.json"
    refreshed = json.loads((Path(__file__).parents[1] / "reports" / "openaq_comparison.json").read_text(encoding="utf-8"))

    report_path.write_text(json.dumps(refreshed), encoding="utf-8")
    pages._render_openaq_comparison()

    old = {key: value for key, value in refreshed.items()
           if key not in {"coverage_audit", "pooled_results", "spatial_offset_analysis", "network_group_results"}}
    for location in old.get("locations", []):
        for key in ("pagination", "pagination_incomplete", "hours_per_month",
                    "sensor_history_first_reason", "sensor_history_latest_reason"):
            location.pop(key, None)
    report_path.write_text(json.dumps(old), encoding="utf-8")
    pages._render_openaq_comparison()

    report_path.unlink()
    pages._render_openaq_comparison()


def test_openaq_page_handles_legacy_rerun_required_spread_marker(monkeypatch, tmp_path):
    # Compatibility only: a pre-refresh report used this marker; the current snapshot has computed values.
    import json
    from contextlib import nullcontext

    class FakeStreamlit:
        def __getattr__(self, name):
            if name == "expander":
                return lambda *args, **kwargs: nullcontext()
            return lambda *args, **kwargs: None

    monkeypatch.setattr(pages, "st", FakeStreamlit())
    monkeypatch.setattr(pages, "ROOT_DIR", tmp_path)
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    (report_dir / "openaq_comparison.json").write_text(json.dumps({
        "status": "ok", "locations": [], "direct_darussalam_2023_2024_available": False,
        "spatial_offset_analysis": {"24h": {
            "monitor_pairs": [], "common_all_monitor_hours": 0,
            "minimum_shared_hours_for_pair": 100,
            "pairwise_monitor_mean_spread": {"status": "rerun_required"},
        }},
    }), encoding="utf-8")
    pages._render_openaq_comparison()


def test_seasonal_fallback_page_shows_one_card_without_48h_warning(monkeypatch):
    from contextlib import nullcontext

    calls = []
    class FakeStreamlit:
        def __getattr__(self, name):
            if name == "container":
                return lambda *args, **kwargs: nullcontext()
            def record(*args, **kwargs):
                calls.append((name, args, kwargs))
            return record
    monkeypatch.setattr(pages, "st", FakeStreamlit())
    pages._render_forecast({
        "now": __import__("pandas").Timestamp("2026-09-30 10:00"),
        "is_demo": False,
        "baseline_fallback": True,
        "source_warnings": ["Weather unavailable; HTTP 429: shared IP limit; using seasonal averages."],
    })
    headers = [args[0] for name, args, _ in calls if name == "subheader"]
    warnings = [args[0] for name, args, _ in calls if name == "warning"]
    markdown = " ".join(str(args[0]) for name, args, _ in calls if name == "markdown")
    assert headers == ["Seasonal average for October"]
    october_notes = [warning for warning in warnings if warning == pages.OCTOBER_RELIABILITY_NOTE]
    assert len(october_notes) == 1
    assert october_notes[0] == "Less reliable in October: limited evidence (13 of 17 October days covered in 2024; one 2026 point estimate from 2 monitors)"
    assert "Low confidence" not in markdown
    assert "Night 00–05" in markdown and "Evening 18–23" in markdown


def test_live_range_explains_category_span():
    assert pages._category_span_text(140, 60, 240) == "Most likely Very Unhealthy; the range spans Unhealthy to Hazardous."


def test_failed_48h_gate_displays_seasonal_average_instead_of_model(monkeypatch):
    from contextlib import nullcontext
    import pandas as pd

    calls = []
    class FakeColumn:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def container(self, *args, **kwargs):
            return nullcontext()

    class FakeStreamlit:
        def __getattr__(self, name):
            if name == "columns":
                return lambda *args, **kwargs: [FakeColumn(), FakeColumn()]
            if name == "container":
                return lambda *args, **kwargs: nullcontext()
            def record(*args, **kwargs):
                calls.append((name, args, kwargs))
            return record

    original_seasonal = pages.seasonal_daily_outlook
    target24 = pd.Timestamp("2026-12-10")
    target48 = pd.Timestamp("2026-12-11")
    seasonal24 = original_seasonal(target24)
    seasonal48 = original_seasonal(target48)
    live24 = {**seasonal24, "daily_mean": {
        **seasonal24["daily_mean"],
        "lower": seasonal24["daily_mean"]["point"] - 10.0,
        "upper": seasonal24["daily_mean"]["point"] + 10.0,
    }}
    model_outlook = {
        "24h": {"target_date": target24, "aggregates": live24, "baseline": False, "seasonal": seasonal24},
        "48h": {"target_date": target48, "aggregates": {**seasonal48, "daily_mean": {**seasonal48["daily_mean"], "point": 999.0, "category": "Hazardous"}}, "baseline": False, "seasonal": seasonal48},
    }
    monkeypatch.setattr(pages, "st", FakeStreamlit())
    monkeypatch.setattr(pages, "load_live_models", lambda: object())
    monkeypatch.setattr(pages, "daily_outlook_at", lambda *args, **kwargs: {"outlooks": model_outlook})
    pages._render_forecast({
        "now": pd.Timestamp("2026-12-09 10:00"), "is_demo": False,
        "baseline_fallback": False, "weather": pd.DataFrame(),
        "age_hours": 0.0, "weather_age_hours": 0.0,
        "weather_source": "test weather source",
    })

    headings = [args[0] for name, args, _ in calls if name == "subheader"]
    metrics = [args for name, args, _ in calls if name == "metric"]
    notices = [args[0] for name, args, _ in calls if name in {"info", "warning"}]
    assert any("Seasonal average · Day after tomorrow" in heading for heading in headings)
    assert metrics[1][1] == f"{seasonal48['daily_mean']['point']:.1f} µg/m³"
    assert metrics[1][1] != "999.0 µg/m³"
    assert any("Showing the seasonal average for the day after tomorrow, not a model forecast" in note for note in notices)


def test_weather_fallback_workflow_is_restricted_and_replaces_one_commit():
    workflow = (Path(__file__).parents[1] / ".github" / "workflows" / "publish-weather-fallback.yml").read_text(encoding="utf-8")
    assert 'cron: "7 * * * *"' in workflow
    assert "workflow_dispatch:" in workflow
    assert "push:" not in workflow and "pull_request:" not in workflow
    assert "github.repository == 'raiyan-mahmud-git/dhaka-pm25-forecaster'" in workflow
    assert "runs-on: ubuntu-24.04" in workflow
    assert "permissions:\n  contents: write" in workflow
    assert "timeout-minutes: 10" in workflow
    assert "actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683" in workflow
    assert "actions/setup-python@a26af69be951a213d495a4c3e4e4022e16d87065" in workflow
    assert "concurrency:" in workflow and "--force origin HEAD:refs/heads/live-data" in workflow
    assert "--orphan" in workflow
    assert "secrets." not in workflow


def test_all_page_tables_and_charts_convert_to_arrow(monkeypatch):
    """Smoke all four pages against checked-in reports using Streamlit's Arrow input contract."""
    from contextlib import nullcontext
    import datetime
    import warnings
    import pyarrow as pa

    class ColumnConfig:
        @staticmethod
        def NumberColumn(*args, **kwargs):
            return {"args": args, "kwargs": kwargs}
        TextColumn = NumberColumn

    class FakeColumn:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def container(self, *args, **kwargs):
            return nullcontext()

    class FakeStreamlit:
        column_config = ColumnConfig
        def __getattr__(self, name):
            if name in {"columns", "tabs"}:
                factory = FakeColumn if name == "columns" else lambda: nullcontext()
                return lambda count, *args, **kwargs: [factory() for _ in range(count if isinstance(count, int) else len(count))]
            if name in {"expander", "container"}:
                return lambda *args, **kwargs: nullcontext()
            if name == "date_input":
                return lambda *args, **kwargs: kwargs.get("value")
            if name in {"dataframe", "table", "data_editor"}:
                def check_frame(data, *args, **kwargs):
                    frame = data if hasattr(data, "columns") else data.to_frame()
                    pa.Table.from_pandas(frame, preserve_index=False)
                return check_frame
            if name in {"line_chart", "bar_chart"}:
                def check_chart(data, *args, **kwargs):
                    if hasattr(data, "to_frame") and not hasattr(data, "columns"):
                        data = data.to_frame()
                    if hasattr(data, "columns"):
                        pa.Table.from_pandas(data, preserve_index=False)
                return check_chart
            return lambda *args, **kwargs: None

    monkeypatch.setattr(pages, "st", FakeStreamlit())
    monkeypatch.setattr(pages, "_cached_ledger_frames", lambda: pages.LedgerSnapshot(
        pd.DataFrame(), pd.DataFrame(), "empty", "not_requested"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pages.render_page("Forecast", {
            "now": __import__("pandas").Timestamp("2026-12-09 10:00"),
            "is_demo": True,
            "baseline_fallback": False,
            "source": "historical demo",
        })
        pages.render_page("History Explorer", {})
        pages.render_page("Model Performance", {})
        pages.render_page("About / Data", {"now": datetime.datetime(2026, 12, 9, 10, 0)})
