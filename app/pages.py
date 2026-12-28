"""Streamlit page renderers for forecast, history, performance, and attribution."""

from __future__ import annotations

import json
from pathlib import Path
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

from app.data_sources import (
    empty_weather,
    describe_openmeteo_error,
    fetch_openmeteo_cams_pm25,
    fetch_openmeteo_weather,
    fetch_weather_snapshot,
    freshness_state,
    latest_valid_reading,
    load_bundled_demo_pm25,
    load_bundled_demo_weather,
    placeholder_demo_pm25,
    WEATHER_CACHE_TTL_SECONDS,
)
from app.inference import (
    daily_outlook_at,
    forecast_at,
    live_models_gate_passed,
    load_live_models,
    load_models,
    seasonal_baseline_forecast,
    seasonal_daily_outlook,
)
from app.ledger_sources import LedgerSnapshot, fetch_ledger_snapshot
from src.analysis.ledger_report import issuance_summary, report_from_frames
from src.config import EPA_PM25_CATEGORIES, FIGURES_DIR, ROOT_DIR
from src.features.build_features import pm25_to_epa_category

APP_DATA_DIR = ROOT_DIR / "app" / "data"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"
LIVE_METRICS_PATH = ROOT_DIR / "models" / "live_metrics.json"
ANALYSIS_PATH = ROOT_DIR / "models" / "phase3_analysis.json"
README_PATH = ROOT_DIR / "README.md"
OCTOBER_RELIABILITY_NOTE = (
    "Less reliable in October: limited evidence (13 of 17 October days covered in 2024; "
    "one 2026 point estimate from 2 monitors)"
)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_ledger_frames() -> LedgerSnapshot:
    return fetch_ledger_snapshot()


@st.cache_data(ttl=WEATHER_CACHE_TTL_SECONDS, show_spinner=False)
def _cached_cams_pm25(now_label: pd.Timestamp) -> pd.DataFrame:
    return fetch_openmeteo_cams_pm25(now_label)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_weather() -> pd.DataFrame:
    return fetch_openmeteo_weather()


@st.cache_data(ttl=300, show_spinner=False)
def _cached_weather_snapshot(now_label: pd.Timestamp) -> tuple[pd.DataFrame, float]:
    return fetch_weather_snapshot(now_label)


def _now_label() -> pd.Timestamp:
    """Return the current naive Asia/Dhaka hour-ending label used by training."""
    return pd.Timestamp(datetime.now(ZoneInfo("Asia/Dhaka")).replace(tzinfo=None)).floor("h")


def _seasonal_fallback_context(now_label: pd.Timestamp, pm: pd.DataFrame, latest_ts, latest_value, age_hours, warning: str, *, weather_error: str | None = None) -> dict:
    return {
        "pm": pm,
        "weather": empty_weather(),
        "now": now_label,
        "latest_timestamp": latest_ts,
        "current_pm25": latest_value,
        "age_hours": age_hours,
        "freshness": "baseline",
        "source": "train-fitted seasonal mean baseline",
        "is_demo": False,
        "baseline_fallback": True,
        "source_warnings": [warning],
        "weather_error": weather_error,
        "baseline_forecasts": {f"{h}h": seasonal_baseline_forecast(now_label, h) for h in (24, 48)},
    }


def get_forecast_context(*, include_current_cams: bool = False) -> dict:
    now_label = _now_label()
    if st.session_state.get("offline_demo", False):
        pm = placeholder_demo_pm25(now_label)
        return {"pm": pm, "weather": empty_weather(), "now": now_label,
                "latest_timestamp": now_label, "current_pm25": None, "age_hours": 0.0,
                "freshness": "demo", "source": "synthetic offline preview", "is_demo": True,
                "baseline_fallback": False, "source_warnings": ["Offline preview mode is enabled."],
                "weather_error": None}
    if not live_models_gate_passed():
        pm, description = load_bundled_demo_pm25(now_label)
        try:
            weather = load_bundled_demo_weather()
        except (OSError, ValueError, KeyError, pd.errors.ParserError):
            weather = empty_weather()
        latest_ts, latest_value = latest_valid_reading(pm)
        return {"pm": pm, "weather": weather, "now": latest_ts or now_label,
                "latest_timestamp": latest_ts, "current_pm25": latest_value, "age_hours": None,
                "freshness": "demo", "source": description, "is_demo": True,
                "baseline_fallback": False,
                "source_warnings": ["The 24-hour model did not pass its 2024 CI gate; showing historical demo mode."],
                "weather_error": None if not weather.empty else "Weather for the historical demo is unavailable."}

    empty_pm = pd.DataFrame(columns=["pm25", "status"], index=pd.DatetimeIndex([], name="timestamp"))
    direct_error = None
    weather_source = "Open-Meteo Weather Forecast API"
    try:
        weather = _cached_weather()
        usable = weather.loc[weather.index <= now_label]
        usable = usable.loc[pd.to_numeric(usable.get("era5_temp", pd.Series(index=usable.index, dtype=float)), errors="coerce").notna()]
        newest_weather = usable.index.max() if not usable.empty else None
        if newest_weather is None:
            raise ValueError("No usable weather forecast values at or before the current hour")
        weather_age = max(0.0, (now_label - newest_weather).total_seconds() / 3600)
        if weather_age > 2:
            raise ValueError(f"newest Open-Meteo weather hour is {weather_age:.1f} hours old; limit is 2 hours")
    except Exception as exc:
        direct_error = describe_openmeteo_error(exc)
        try:
            weather, snapshot_age = _cached_weather_snapshot(now_label)
            usable = weather.loc[weather.index <= now_label]
            usable = usable.loc[pd.to_numeric(usable.get("era5_temp", pd.Series(index=usable.index, dtype=float)), errors="coerce").notna()]
            newest_weather = usable.index.max() if not usable.empty else None
            if newest_weather is None:
                raise ValueError("snapshot has no usable weather through the current hour")
            weather_age = max(snapshot_age, max(0.0, (now_label - newest_weather).total_seconds() / 3600))
            if weather_age > 2:
                raise ValueError(f"snapshot is {weather_age:.1f} hours old; limit is 2 hours")
            weather_source = "GitHub live-data weather snapshot (Open-Meteo)"
        except Exception as snapshot_exc:
            snapshot_error = describe_openmeteo_error(snapshot_exc)
            detail = f"Open-Meteo API: {direct_error}; published snapshot: {snapshot_error}"
            return _seasonal_fallback_context(
                now_label, empty_pm, None, None, None,
                f"Weather unavailable; showing the seasonal baseline. Diagnostics: {detail}",
                weather_error=detail,
            )

    latest_pm_ts = latest_pm_value = None
    pm = empty_pm
    if include_current_cams:
        try:
            pm = _cached_cams_pm25(now_label)
            latest_pm_ts, latest_pm_value = latest_valid_reading(pm)
        except Exception:
            pm, latest_pm_ts, latest_pm_value = empty_pm, None, None
    if weather_age > 2:
        return _seasonal_fallback_context(
            now_label, pm, latest_pm_ts, latest_pm_value, weather_age,
            f"Weather is {weather_age:.1f} hours old, over the 2-hour limit; showing the seasonal baseline.",
            weather_error=direct_error,
        )
    warnings = []
    if direct_error:
        warnings.append(f"Using the published GitHub weather snapshot; direct Open-Meteo request failed ({direct_error}).")
    if include_current_cams and latest_pm_value is None:
        warnings.append("Optional current CAMS PM₂.₅ estimate is unavailable; forecasts do not use it.")
    return {"pm": pm, "weather": weather, "now": now_label,
            "latest_timestamp": latest_pm_ts, "current_pm25": latest_pm_value,
            "age_hours": weather_age, "weather_age_hours": weather_age,
            "freshness": "fresh", "source": f"{weather_source} + calendar; PM₂.₅ not used",
            "is_demo": False, "baseline_fallback": False, "source_warnings": warnings,
            "weather_error": direct_error, "weather_source": weather_source}

def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def parse_published_readme_summary(text: str) -> dict:
    """Read the published base-rate and always-positive figures absent from JSON."""
    summary: dict = {"base_rates": {}, "always_positive": {}}
    for split in ("train", "val", "test"):
        match = re.search(rf"`{split}`:\s*`([\d.]+)%\s*/\s*([\d.]+)%`", text)
        if match:
            summary["base_rates"][split] = {
                "gt35_5": float(match.group(1)), "gt55_5": float(match.group(2))
            }
    for horizon in (24, 48):
        row = re.search(rf"\|\s*\*\*t\+{horizon}h\*\*\s*\|\s*Always-Positive\s*\|([^\n]+)", text)
        if row:
            cells = [cell.strip().strip("`* ") for cell in row.group(1).split("|") if cell.strip()]
            if len(cells) >= 2:
                try:
                    summary["always_positive"][str(horizon)] = {
                        "f1_35_5": float(cells[-2].replace("%", "")),
                        "f1_55_5": float(cells[-1].replace("%", "")),
                    }
                except ValueError:
                    pass
    return summary


def _load_published_summary() -> dict:
    try:
        return parse_published_readme_summary(README_PATH.read_text(encoding="utf-8"))
    except OSError:
        return {"base_rates": {}, "always_positive": {}}


def _load_history_csv(name: str) -> pd.DataFrame | None:
    path = APP_DATA_DIR / name
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path)
        if "timestamp" in frame:
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        return frame
    except (OSError, ValueError, pd.errors.ParserError):
        return None


def _openaq_display_monitor(name: str) -> str:
    """Shorten location labels for readable OpenAQ tables."""
    value = re.sub(r"\s*\[DPHI-C2AHR Unit, JU \(s\d+\)\]\s*$", "", str(name), flags=re.I)
    value = re.sub(r"\s*\|\s*Dhaka\s*(?:\||l)\s*Smart Air Bangladesh\s*$", "", value, flags=re.I)
    value = re.sub(r"\s*\|\s*Smart Air Bangladesh\s*$", "", value, flags=re.I)
    return value.strip()


def _openaq_network_label(name: str, provider: str | None = None) -> str:
    normalized = str(name).lower()
    if "smart air bangladesh" in normalized:
        return "Smart Air Bangladesh"
    if "dphi-c2ahr unit" in normalized:
        return "AirGradient · DPHI-C2AHR"
    return str(provider or "Other / not stated")


def _render_openaq_comparison() -> None:
    """Render the committed, precomputed report; the app makes no OpenAQ calls."""
    st.subheader("OpenAQ monitor comparison (external check)")
    path = ROOT_DIR / "reports" / "openaq_comparison.json"
    try:
        result = _read_json(path)
    except (OSError, ValueError, TypeError):
        result = {"status": "not_generated", "locations": []}
    if result.get("status") == "needs_api_key" or result.get("status") == "not_generated":
        st.info("OpenAQ results have not been generated. A maintainer can run `python -m src.models.build_openaq_comparison` with OPENAQ_API_KEY configured locally.")
        return
    if not result.get("locations"):
        st.info(f"OpenAQ comparison unavailable ({result.get('status', 'no results')}).")
        return
    st.caption(f"Window: {result.get('comparison_period', 'sensor history metadata only')} · {result.get('locations_inspected', 0)} nearest locations inspected · OpenAQ API v3. Provider and attribution fields are shown as supplied by OpenAQ; follow OpenAQ and provider terms.")
    if result.get("snapshot_audit_status") == "refresh_required":
        st.warning("This checked-in result predates the coverage audit. It has returned-value dates and monthly counts, but not sensor datetimeFirst/datetimeLast, pagination totals, pooled confidence intervals, or shared-hour monitor offsets. Refresh the report locally to populate those fields.")
    incomplete_locations = result.get("coverage_audit", {}).get("incomplete_locations", [])
    if incomplete_locations:
        st.warning("Hourly history is incomplete for " + ", ".join(incomplete_locations) + ". The report records the failed year/page; rerun the local builder to retry those years.")
    summary_rows = []
    for location in result.get("locations", []):
        for horizon, comparison in location.get("comparison", {}).items():
            if not comparison:
                continue
            model = comparison["model"]
            baseline = comparison["seasonal_mean_baseline"]
            ci = comparison["paired_daily_block_bootstrap_95pct_ci_model_minus_baseline_mae"]
            summary_rows.append({
                "Monitor": _openaq_display_monitor(location["location"]),
                "Network": _openaq_network_label(location["location"], location.get("provider")),
                "Horizon": horizon,
                "Hours": comparison["n"], "Months": len(comparison.get("months_covered", [])),
                "Model MAE": model["mae_ug_m3"], "Seasonal MAE": baseline["mae_ug_m3"],
                "ΔMAE model − baseline": model["mae_ug_m3"] - baseline["mae_ug_m3"],
                "Paired day-block 95% CI": f"[{ci[0]:.1f}, {ci[1]:.1f}]",
                "Model bias": model["bias_ug_m3"], "Model corr.": model["correlation"],
                "Model deseasonalized corr.": model.get("deseasonalized_correlation"),
            })
    st.subheader("Summary by monitor and horizon")
    if summary_rows:
        st.dataframe(pd.DataFrame(summary_rows).round(1), hide_index=True, width="stretch")
    else:
        st.info("No monitor has enough valid hourly data for model comparison.")
    pooled = result.get("pooled_results", {})
    pooled_rows = []
    for horizon, metric in pooled.items():
        model, baseline = metric["model"], metric["seasonal_mean_baseline"]
        ci = metric["paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae"]
        pooled_rows.append({"Pooled monitors": f"{metric['n_monitors']} monitors", "Horizon": horizon,
                            "Monitor-hours": metric["n_monitor_hours"], "Months": len(metric["months_covered"]),
                            "Model MAE": model["mae_ug_m3"], "Seasonal MAE": baseline["mae_ug_m3"],
                            "ΔMAE": model["mae_ug_m3"] - baseline["mae_ug_m3"],
                            "Day-clustered 95% CI": f"[{ci[0]:.1f}, {ci[1]:.1f}]",
                            "Model bias": model["bias_ug_m3"], "Model corr.": model["correlation"],
                            "Deseasonalized corr.": model.get("deseasonalized_correlation")})
    if pooled_rows:
        st.subheader("Pooled across monitors")
        st.dataframe(pd.DataFrame(pooled_rows).round(1), hide_index=True, width="stretch")
        st.caption("Bootstrap resamples calendar days as clusters and keeps every monitor observation on each sampled day together; it does not treat nearby monitors exposed to common weather as independent.")
    elif result.get("snapshot_audit_status") == "refresh_required":
        st.info("Pooled day-clustered results are not in this older snapshot.")
    named_row = next((loc for loc in result.get("locations", [])
                      if loc.get("location", "").startswith("Dhanmondi, Road No. 7")), None)
    if named_row:
        named_24 = named_row.get("comparison", {}).get("24h") or {}
        seasonal_counts = named_24.get("by_season", {})
        if seasonal_counts:
            counts = " / ".join(str(seasonal_counts.get(season, {}).get("n", 0))
                                 for season in ("Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"))
            st.caption(f"The seasonal-count row {counts} is Dhanmondi, Road No. 7 · 24h comparison (same target-hour coverage at 48h); returned measurements span {named_row.get('first_returned_hour') or 'unknown'} to {named_row.get('latest_measurement') or 'unknown'}.")
    st.info("These are nearby monitors, not Darussalam: several are AirGradient-provider low-cost devices, the exact device model is not supplied, and short histories may cover only part of a season. Treat the comparison as indicative; the current checked-in snapshot has no 2023–2024 returned readings.")
    if not result.get("direct_darussalam_2023_2024_available", False):
        st.info("No listed OpenAQ monitor has measurement history in 2023–2024, so a direct overlap with Darussalam cannot be calculated.")
    spatial = result.get("spatial_offset_analysis", {})
    network_results = result.get("network_group_results", {})
    if spatial and network_results:
        spread = (spatial.get("24h", {}).get("pairwise_monitor_mean_spread") or {})
        levels = (network_results.get("24h", {}).get("matched_network_levels") or {})
        if spread.get("range_ug_m3") is not None:
            st.write(
                f"Pair-specific monitor means span {spread['minimum_monitor_mean_ug_m3']:.1f}–"
                f"{spread['maximum_monitor_mean_ug_m3']:.1f} µg/m³ (spread {spread['range_ug_m3']:.1f}); "
                f"on matched cross-network hours, {levels.get('network_a', 'DPHI-C2AHR')} averages "
                f"{levels.get('network_a_mean_ug_m3', float('nan')):.1f} vs "
                f"{levels.get('network_b_mean_ug_m3', float('nan')):.1f} µg/m³ for "
                f"{levels.get('network_b', 'Smart Air Bangladesh')} "
                f"({levels.get('network_a_to_b_mean_ratio', float('nan')):.2f}×; "
                f"gap {levels.get('network_a_minus_b_mean_gap_ug_m3', float('nan')):.1f})."
            )
        st.write("These monitors disagree with one another by tens of µg/m³ across sites, so absolute bias against any single monitor is not informative.")
        network_fragments = []
        for label in ("AirGradient · DPHI-C2AHR", "Smart Air Bangladesh"):
            parts = []
            for horizon in ("24h", "48h"):
                metric = (network_results.get(horizon, {}).get("networks") or {}).get(label)
                if not metric:
                    continue
                ci = metric["paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae"]
                diff = metric["mae_difference_model_minus_baseline_ug_m3"]
                result_word = "beats" if ci[1] < 0 else ("worsens" if ci[0] > 0 else "does not clearly beat")
                parts.append(
                    f"{horizon} ({metric['n_monitor_hours']:,} h, {metric['n_monitors']} monitors): "
                    f"{result_word} baseline by {diff:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]"
                )
            if parts:
                network_fragments.append(f"{label}: " + "; ".join(parts))
        if network_fragments:
            st.write("Per-network model vs seasonal-mean MAE (day-clustered 95% CI): " + " · ".join(network_fragments) + ".")
    for horizon, analysis in spatial.items():
        with st.expander(f"Spatial offsets and monitor agreement · {horizon}"):
            pair_rows = []
            for pair in analysis.get("monitor_pairs", []):
                a_name, b_name = pair.get("monitor_a", ""), pair.get("monitor_b", "")
                a_mean = pair.get("monitor_a_mean_on_shared_hours_ug_m3")
                b_mean = pair.get("monitor_b_mean_on_shared_hours_ug_m3")
                pair_rows.append({
                    "Monitor A": _openaq_display_monitor(a_name),
                    "Network A": _openaq_network_label(a_name),
                    "Monitor B": _openaq_display_monitor(b_name),
                    "Network B": _openaq_network_label(b_name),
                    "Shared hours": pair.get("shared_hours"),
                    "Monitor A mean on shared hours (µg/m³)": a_mean,
                    "Monitor B mean on shared hours (µg/m³)": b_mean,
                    "A/B mean ratio": a_mean / b_mean if a_mean and b_mean else None,
                    "Mean offset A − B (µg/m³)": pair.get("mean_difference_a_minus_b_ug_m3"),
                    "Correlation": pair.get("correlation"),
                })
            pair_frame = pd.DataFrame(pair_rows)
            pair_config = {
                "Monitor A": st.column_config.TextColumn("Monitor A", width="medium"),
                "Network A": st.column_config.TextColumn("Network A", width="medium"),
                "Monitor B": st.column_config.TextColumn("Monitor B", width="medium"),
                "Network B": st.column_config.TextColumn("Network B", width="medium"),
                "Shared hours": st.column_config.NumberColumn("Shared hours", format="%d", width="small"),
                "Monitor A mean on shared hours (µg/m³)": st.column_config.NumberColumn("Monitor A mean on shared hours (µg/m³)", format="%.1f", width="medium"),
                "Monitor B mean on shared hours (µg/m³)": st.column_config.NumberColumn("Monitor B mean on shared hours (µg/m³)", format="%.1f", width="medium"),
                "A/B mean ratio": st.column_config.NumberColumn("A/B mean ratio", format="%.1f", width="small"),
                "Mean offset A − B (µg/m³)": st.column_config.NumberColumn("Mean offset A − B (µg/m³)", format="%.1f", width="small"),
                "Correlation": st.column_config.NumberColumn("Correlation", format="%.2f", width="small"),
            }
            st.dataframe(pair_frame, column_config=pair_config, hide_index=True, width="stretch")
            means = analysis.get("pairwise_monitor_mean_spread") or {}
            if means.get("range_ug_m3") is not None:
                st.write(f"Pair-specific monitor means range from {means['minimum_monitor_mean_ug_m3']:.1f} to {means['maximum_monitor_mean_ug_m3']:.1f} µg/m³ (spread {means['range_ug_m3']:.1f}); each mean uses that pair's shared hours.")
            elif means.get("status") == "rerun_required":
                st.info("This snapshot predates the pairwise monitor-mean calculation; rerun the local builder to populate it.")
            common_hours = analysis.get("common_all_monitor_hours")
            common_note = (f"{common_hours} hours are shared by every included monitor. "
                           if common_hours is not None else "The common-hour intersection for the filtered monitor set awaits a report refresh. ")
            st.caption(f"{common_note}Pair means, offsets, and correlations use at least {analysis.get('minimum_shared_hours_for_pair', 100)} identical shared hours; numeric columns remain µg/m³ and ratios are Monitor A ÷ Monitor B.")
    if not spatial and result.get("snapshot_audit_status") == "refresh_required":
        st.info("Shared-hour monitor offsets and their bias-spread analysis are not in this older snapshot.")
    for location in result.get("locations", []):
        audit = location.get("pagination", {})
        flag = " · INCOMPLETE" if audit.get("incomplete") else (" · TRUNCATED" if audit.get("truncated") else "")
        with st.expander(f"{location['location']} · {location.get('hourly_values_in_query', 0):,} valid hourly values{flag}"):
            st.caption(f"{location['provider']} · {location['reference_or_low_cost']} · sensor: {location['sensor_type']} · units: {location['units']} · license: {location['license']} · attribution: {location['source_attribution']} · {location.get('distance_km')} km from Darussalam.")
            first = location.get("sensor_history_first")
            last = location.get("sensor_history_latest")
            first_reason = location.get("sensor_history_first_reason")
            last_reason = location.get("sensor_history_latest_reason")
            first_label = first or f"n/a ({first_reason or 'no reason recorded'})"
            last_label = last or f"n/a ({last_reason or 'no reason recorded'})"
            st.write(f"OpenAQ sensor datetimeFirst/Last: {first_label} → {last_label}; reported history: {location.get('sensor_history_length_days') if location.get('sensor_history_length_days') is not None else 'n/a'} days. Returned values: {location.get('first_returned_hour') or 'none'} → {location.get('latest_measurement') or 'none'}.")
            if audit:
                st.write(f"Coverage query: {location.get('query_window')} · limit {audit.get('requested_limit_per_page', 'n/a')} per page · {audit.get('pages_requested', 'n/a')} page requests · OpenAQ total found: {audit.get('reported_total_found') if audit.get('reported_total_found') is not None else audit.get('found_total_reason', 'unavailable')} · valid hourly values: {location.get('hourly_values_in_query', 0):,} · truncated: {audit.get('truncated', 'unknown')} · incomplete: {audit.get('incomplete', 'unknown')}.")
                if audit.get("pages"):
                    st.dataframe(pd.DataFrame(audit["pages"]), hide_index=True, width="stretch")
                if audit.get("failure_reason"):
                    st.warning(audit["failure_reason"])
            else:
                st.caption("Pagination totals were not retained in this older report snapshot; regenerate with the builder to audit complete coverage.")
            month_counts = location.get("hours_per_month")
            if month_counts:
                monthly_rows = [{"Month": month, "Valid hours (blank = not fetched)": count}
                                for month, count in month_counts.items()]
                monthly_frame = pd.DataFrame(monthly_rows)
                monthly_column = "Valid hours (blank = not fetched)"
                monthly_frame[monthly_column] = pd.to_numeric(monthly_frame[monthly_column], errors="coerce")
                st.dataframe(monthly_frame, hide_index=True, width="stretch")
            if location.get("hourly_values_in_query", 0) == 0:
                if audit.get("incomplete"):
                    st.info("The hourly history request failed before values were retrieved. A displayed total of zero means not fetched, not that the monitor had no readings.")
                else:
                    st.info("OpenAQ completed the query and reported no valid hourly PM₂.₅ values for this sensor in the query window.")
                continue
            for horizon, comparison in location.get("comparison", {}).items():
                if not comparison:
                    continue
                st.markdown(f"**{horizon} outlook comparison · different site from Darussalam**")
                model, baseline = comparison["model"], comparison["seasonal_mean_baseline"]
                ci = comparison["paired_daily_block_bootstrap_95pct_ci_model_minus_baseline_mae"]
                st.dataframe(pd.DataFrame([
                    {"Series": "Weather/calendar model", "MAE": model["mae_ug_m3"], "Bias": model["bias_ug_m3"], "Correlation": model["correlation"], "Deseasonalized correlation": model.get("deseasonalized_correlation")},
                    {"Series": "Seasonal mean (month/hour)", "MAE": baseline["mae_ug_m3"], "Bias": baseline["bias_ug_m3"], "Correlation": baseline["correlation"], "Deseasonalized correlation": baseline.get("deseasonalized_correlation")},
                ]).round(1), hide_index=True, width="stretch")
                st.caption(f"Paired day-block 95% CI for model − seasonal baseline MAE: [{ci[0]:.1f}, {ci[1]:.1f}] µg/m³.")
                if not month_counts:
                    monthly_rows = [{"Month": month, "Valid hours (blank = not fetched)": count} for month, count in comparison["hours_per_month"].items()]
                    monthly_frame = pd.DataFrame(monthly_rows)
                    monthly_column = "Valid hours (blank = not fetched)"
                    monthly_frame[monthly_column] = pd.to_numeric(monthly_frame[monthly_column], errors="coerce")
                    st.dataframe(monthly_frame, hide_index=True, width="stretch")
                if comparison.get("by_season"):
                    st.markdown(f"Seasonal detail · {location['location']} · {horizon}")
                    st.dataframe(pd.DataFrame([{"Season": season, **values} for season, values in comparison["by_season"].items()]).round(1), hide_index=True, width="stretch")
    st.caption("OpenAQ hourly averages are from different sites and are not Darussalam truth or model inputs. AirGradient describes its outdoor monitors as low-cost; these AirGradient-provider readings are indicative, not reference-grade, while OpenAQ does not identify the exact model. Other sensor types are not inferred. Forecast comparisons use retrospective Open-Meteo Historical Forecast weather. [AirGradient monitor description](https://www.airgradient.com/outdoor/). [OpenAQ terms and attribution](https://docs.openaq.org/about/terms).")


def _weather_source_caption(context: dict) -> str:
    source = context.get("weather_source", "Open-Meteo Weather Forecast API")
    if source == "GitHub live-data weather snapshot (Open-Meteo)":
        age = context.get("weather_age_hours", context.get("age_hours"))
        timing = f"snapshot from {age:.1f} hours ago"
    else:
        timing = "fetched just now"
    return f"Weather source: {source} · {timing} · PM₂.₅ readings are not model inputs."


def _category_color(color: str) -> str:
    return f"var(--category-{color.lstrip('#')}, {color})"


def _range_bar(lower: float, upper: float, point: float, seasonal: float) -> str:
    start, end = min(lower, seasonal, point), max(upper, seasonal, point)

    def position(value: float) -> float:
        return (value - start) / (end - start) * 100 if end > start else 50.0

    return (
        "<div class='outlook-range' aria-hidden='true'>"
        f"<span class='outlook-range-interval' style='left:{position(lower):.2f}%;width:{position(upper) - position(lower):.2f}%'></span>"
        f"<span class='outlook-range-point' style='left:{position(point):.2f}%'></span>"
        f"<span class='outlook-range-seasonal' style='left:{position(seasonal):.2f}%'></span></div>"
    )


def _render_forecast(context: dict) -> None:
    st.title("Dhaka air outlook")
    st.caption("Expected PM₂.₅ outlook for tomorrow and the day after tomorrow. It does not use today's measured readings.")
    ts = context["now"]
    if context.get("baseline_fallback"):
        st.warning(context.get("source_warnings", ["Weather is unavailable or more than two hours old; showing seasonal averages, not model forecasts."])[0])
    elif context["is_demo"]:
        st.warning(f"DEMO MODE · {context['source']}. Sample timestamp: {ts.strftime('%d %b %Y, %H:%M')} Asia/Dhaka. This is not a current outlook.")
    else:
        st.caption(_weather_source_caption(context))
        if context.get("weather_error"):
            st.caption(f"Weather diagnostics: direct Open-Meteo request failed ({context['weather_error']}); fallback source is shown above.")
        for warning in context.get("source_warnings", []):
            st.info(warning)

    tomorrow = ts.normalize() + pd.Timedelta(days=1)
    day_after = ts.normalize() + pd.Timedelta(days=2)
    try:
        daily_report = _read_json(ROOT_DIR / "reports" / "operational_daily_weather_validation.json")
        daily_adopted = bool(daily_report["adoption_decision"]["use_daily_outlook"])
    except (OSError, ValueError, KeyError, TypeError):
        daily_report, daily_adopted = {}, False

    if context.get("baseline_fallback"):
        aggregates = seasonal_daily_outlook(tomorrow)
        with st.container(key="forecast_baseline"):
            st.subheader(f"Seasonal average for {tomorrow:%B}")
            st.caption(f"Valid for {tomorrow:%A, %d %B %Y} · Asia/Dhaka · train-fitted month/hour averages")
            st.metric("Expected daily mean PM₂.₅", f"{aggregates['daily_mean']['point']:.1f} µg/m³")
            st.markdown(f"<span style='color:{_category_color(aggregates['daily_mean']['color'])};font-weight:700'>● {aggregates['daily_mean']['category']}</span>", unsafe_allow_html=True)
            if tomorrow.month == 10:
                st.warning(OCTOBER_RELIABILITY_NOTE)
            part_rows = []
            for name, label in (("night_00_05", "Night 00–05"), ("morning_06_11", "Morning 06–11"), ("afternoon_12_17", "Afternoon 12–17"), ("evening_18_23", "Evening 18–23")):
                part = aggregates[name]
                part_rows.append(
                    "<div style='display:grid;grid-template-columns:1fr 1fr 1.2fr;gap:.6rem;padding:.45rem 0;border-bottom:1px solid var(--app-border);align-items:center'>"
                    f"<span>{label}</span><span>{part['point']:.1f} µg/m³</span>"
                    f"<span style='color:{_category_color(part['color'])};font-weight:650'>● {part['category']}</span></div>"
                )
            st.markdown("<div style='font-weight:650;margin:.65rem 0 .15rem'>Day-part means · Asia/Dhaka</div>" + "".join(part_rows), unsafe_allow_html=True)
        return

    if context["is_demo"]:
        outlooks = {
            "24h": {"target_date": tomorrow, "aggregates": seasonal_daily_outlook(tomorrow), "baseline": True},
            "48h": {"target_date": day_after, "aggregates": seasonal_daily_outlook(day_after), "baseline": True},
        }
    else:
        try:
            live_models = None if context["is_demo"] else load_live_models()
            if daily_adopted:
                output = daily_outlook_at(context["weather"], ts,
                                          models=live_models if live_models is not None else load_models(),
                                          calibration=daily_report)
                outlooks = output["outlooks"]
                for horizon, day in outlooks.items():
                    day["target_date"] = day["target_date"]
                    day["baseline"] = False
                    day["seasonal"] = seasonal_daily_outlook(day["target_date"])
                if not daily_report.get("adoption_decision", {}).get("horizons", {}).get("48h", {}).get("passes", False):
                    outlooks["48h"] = {
                        "target_date": day_after,
                        "aggregates": seasonal_daily_outlook(day_after),
                        "baseline": True,
                        "baseline_reason": "The 48h daily model has no demonstrated improvement over the seasonal average.",
                    }
            else:
                hourly = forecast_at(context["pm"], context["weather"], ts,
                                     models=live_models if live_models is not None else load_models())
                st.info("Daily outlook has not passed its 2024 backtest gate; showing explicit target-hour forecasts.")
                columns = st.columns(2)
                for col, horizon in zip(columns, ("24h", "48h"), strict=True):
                    forecast = hourly["forecasts"][horizon]
                    target = forecast["target_timestamp"]
                    seasonal_value = seasonal_baseline_forecast(target - pd.Timedelta(hours=int(horizon[:-1])), int(horizon[:-1]))["point"]
                    pct = (forecast["point"] / seasonal_value - 1) * 100 if seasonal_value else 0
                    category_color = _category_color(forecast["color"])
                    with col.container(key=f"forecast_{horizon}", height="stretch", border=False):
                        st.subheader(f"Expected PM₂.₅ at {target:%H:%M} on {target:%a %d %b}")
                        st.caption(f"Valid for {target:%A, %d %B %Y} · Asia/Dhaka")
                        st.metric("Expected PM₂.₅", f"{forecast['point']:.1f} µg/m³")
                        st.markdown(f"<span style='color:{category_color};font-weight:700'>● {forecast['category']}</span>", unsafe_allow_html=True)
                        st.write(f"Likely range (about 80%): **{forecast['q10']:.1f}–{forecast['q90']:.1f} µg/m³**")
                        st.caption(_category_span_text(forecast["point"], forecast["q10"], forecast["q90"]))
                        st.caption(f"Train-period seasonal mean for this month/hour: {seasonal_value:.1f} µg/m³ · {pct:+.1f}%")
                st.info("This outlook uses modeled weather and calendar patterns, not today's measured PM₂.₅ readings.")
                return
        except Exception as exc:
            st.warning(f"Weather inputs could not support the daily outlook ({type(exc).__name__}); showing the train-fitted seasonal baseline.")
            outlooks = {
                "24h": {"target_date": tomorrow, "aggregates": seasonal_daily_outlook(tomorrow), "baseline": True},
                "48h": {"target_date": day_after, "aggregates": seasonal_daily_outlook(day_after), "baseline": True},
            }

    columns = st.columns(2, gap="medium")
    for col, horizon, date_label in zip(columns, ("24h", "48h"), (tomorrow, day_after), strict=True):
        outlook = outlooks[horizon]
        target_date = outlook["target_date"]
        aggregates = outlook["aggregates"]
        daily = aggregates["daily_mean"]
        with col.container(key=f"forecast_{horizon}", height="stretch", border=False):
            title = "Tomorrow" if horizon == "24h" else "Day after tomorrow"
            label = "Seasonal average · " if outlook.get("baseline_reason") else ""
            st.subheader(f"{label}{title} · {target_date:%a, %d %b %Y}")
            st.caption(f"Valid for {target_date:%A, %d %B %Y} · Asia/Dhaka")
            with st.container(key=f"confidence_{horizon}", border=False):
                if context["is_demo"]:
                    st.info("Demo mode · these cards use train-fitted seasonal averages, not a live model forecast.")
                elif outlook.get("baseline") and outlook.get("baseline_reason"):
                    st.warning("Low confidence: the 48h model has no demonstrated improvement over the seasonal average on the 2024 hindcast. Showing the seasonal average for the day after tomorrow, not a model forecast.")
                elif outlook.get("baseline"):
                    st.info("Seasonal baseline · weather input unavailable or stale; this is not a model forecast.")
                elif horizon == "24h":
                    st.success("The 24h daily gate passes on the 2024 test only; 2023 validation showed no significant improvement at the tested 01:00 or 15:00 times. Skill depends on forecast quality, and the standalone day-1 proxy showed no improvement.")
            st.metric("Expected daily mean PM₂.₅", f"{daily['point']:.1f} µg/m³")
            if not outlook.get("baseline"):
                seasonal = outlook["seasonal"]["daily_mean"]["point"]
                st.markdown(_range_bar(daily["lower"], daily["upper"], daily["point"], seasonal), unsafe_allow_html=True)
            st.markdown(f"<span style='color:{_category_color(daily['color'])};font-weight:700'>● {daily['category']}</span>", unsafe_allow_html=True)
            if not outlook.get("baseline"):
                st.write(f"Likely range (about 80%): **{daily['lower']:.1f}–{daily['upper']:.1f} µg/m³**")
                st.caption(_category_span_text(daily["point"], daily["lower"], daily["upper"]))
                seasonal = outlook["seasonal"]["daily_mean"]["point"]
                pct = (daily["point"] / seasonal - 1) * 100 if seasonal else 0.0
                st.caption(f"Train-period seasonal mean for this date: {seasonal:.1f} µg/m³ · {pct:+.1f}%")
            else:
                st.caption("Train-period seasonal mean by month and hour; no model interval is available.")
            if target_date.month == 10:
                st.warning(OCTOBER_RELIABILITY_NOTE)
            part_rows = []
            for name, label in (("night_00_05", "Night 00–05"), ("morning_06_11", "Morning 06–11"), ("afternoon_12_17", "Afternoon 12–17"), ("evening_18_23", "Evening 18–23")):
                part = aggregates[name]
                part_rows.append(
                    "<div style='display:grid;grid-template-columns:1fr 1fr 1.2fr;gap:.6rem;padding:.45rem 0;border-bottom:1px solid var(--app-border);align-items:center'>"
                    f"<span>{label}</span><span>{part['point']:.1f} µg/m³</span>"
                    f"<span style='color:{_category_color(part['color'])};font-weight:650'>● {part['category']}</span></div>"
                )
            st.markdown("""<div style='font-weight:650;margin:.65rem 0 .15rem'>Day-part means · Asia/Dhaka</div>""" + "".join(part_rows), unsafe_allow_html=True)

    st.info("This outlook uses modeled weather and calendar patterns. It does not use today's measured PM₂.₅ readings or give a safe/unsafe verdict. Conditions at a monitor or your location may differ.")


def _category_span_text(point: float, lower: float, upper: float) -> str:
    likely = pm25_to_epa_category(point)[0]
    low = pm25_to_epa_category(lower)[0]
    high = pm25_to_epa_category(upper)[0]
    if low == high:
        return f"Most likely {likely}; the range stays within {low}."
    return f"Most likely {likely}; the range spans {low} to {high}."


def _render_history() -> None:
    st.title("History explorer")
    st.caption("Derived daily, monthly, seasonal, and hour-of-day summaries for Darussalam.")
    daily = _load_history_csv("history_daily.csv")
    monthly = _load_history_csv("history_monthly.csv")
    seasonal = _load_history_csv("history_seasonal.csv")
    diurnal = _load_history_csv("history_diurnal.csv")
    if daily is None or daily.empty:
        st.info("History data is missing in this checkout. Regenerate it with `python -m src.data.make_app_data` after preparing the local processed CAMS-BD parquet.")
        st.markdown("CAMS-BD measured data: Ansari and Rafi, Mendeley Data, [DOI 10.17632/hwmzyh5w4w.1](https://data.mendeley.com/datasets/hwmzyh5w4w/1), licensed CC BY 4.0.")
        return
    daily["timestamp"] = pd.to_datetime(daily["timestamp"])
    start, end = daily["timestamp"].min().date(), daily["timestamp"].max().date()
    selected = st.date_input("Date range", value=(start, end), min_value=start, max_value=end)
    if isinstance(selected, tuple) and len(selected) == 2:
        filtered = daily[daily["timestamp"].dt.date.between(selected[0], selected[1])]
    else:
        filtered = daily
    st.subheader("Daily mean PM₂.₅")
    st.line_chart(filtered.set_index("timestamp")["pm25"], y_label="µg/m³")
    a, b = st.columns(2)
    with a:
        st.subheader("Average by Bangladesh season")
        if seasonal is not None:
            st.bar_chart(seasonal.set_index("season")["pm25"], y_label="µg/m³")
    with b:
        st.subheader("Average by hour of day")
        if diurnal is not None:
            st.line_chart(diurnal.set_index("hour")["pm25"], y_label="µg/m³")
    if monthly is not None:
        st.subheader("Average by calendar month")
        st.bar_chart(monthly.set_index("month_name")["pm25"], y_label="µg/m³")
    st.caption("Source: measured CAMS-BD Darussalam station. Attribution: Ansari and Rafi, Mendeley Data, DOI 10.17632/hwmzyh5w4w.1, CC BY 4.0.")


def _render_performance() -> None:
    st.title("Model performance")
    st.caption("Held-out 2024 results. The live forecast uses weather/calendar-only results below.")
    try:
        metrics = _read_json(METRICS_PATH)
        live_metrics = _read_json(LIVE_METRICS_PATH)
        analysis = _read_json(ANALYSIS_PATH)
    except (OSError, ValueError) as exc:
        st.error(f"Saved performance reports could not be loaded: {exc}")
        return
    st.subheader("Live weather/calendar model — 2024 test")
    st.caption("Same issue-time rows for each model/baseline pair; live model uses weather and calendar only.")
    live_rows = []
    audit_rows = live_metrics.get("verified_baseline_audit", {}).get("baseline_and_model_comparison", {})
    gate_rows = live_metrics.get("live_source_decision", {}).get("horizons", {})
    for horizon, result in live_metrics["live_compatible_models"].items():
        audited = audit_rows.get(horizon, {}).get("overall_metrics", {})
        model = audited.get("live_model_openmeteo_inputs", result["test"]["Overall"])
        baseline_name = gate_rows.get(horizon, {}).get("best_live_available_baseline", result.get("best_live_available_baseline", "damped_seasonal_plus_cams_anomaly"))
        baseline = audited.get(baseline_name, result["damped_seasonal_baseline"]["Overall"])
        ci = gate_rows.get(horizon, {}).get("bootstrap_ci_against_best", result["weekly_block_bootstrap_95pct_ci_difference"])
        baseline_label = {
            "seasonal_mean_month_hour": "Seasonal mean (month/hour)",
            "damped_seasonal_plus_cams_anomaly": "Damped seasonal + CAMS anomaly",
            "cams_persistence": "CAMS persistence",
        }.get(baseline_name, "Live-available baseline")
        live_rows.extend([
            {"Horizon": horizon, "Input model": "Live model · weather/calendar-only LightGBM", "N": model["n"], "MAE (µg/m³)": round(model["mae"], 2), "Within 1 category (%)": round(model["within_1_category_pct"], 1), "Exact category (%)": round(model["exact_category_accuracy_pct"], 1), "F1 ≥55.5": round(model["f1_at_55_5"], 3), "Paired MAE difference 95% CI": f"[{ci[0]:.2f}, {ci[1]:.2f}]"},
            {"Horizon": horizon, "Input model": f"Live-available baseline · {baseline_label}", "N": baseline["n"], "MAE (µg/m³)": round(baseline["mae"], 2), "Within 1 category (%)": round(baseline["within_1_category_pct"], 1), "Exact category (%)": round(baseline["exact_category_accuracy_pct"], 1), "F1 ≥55.5": round(baseline["f1_at_55_5"], 3), "Paired MAE difference 95% CI": "—"},
        ])
    seasonal_24 = audit_rows.get("24h", {}).get("overall_metrics", {}).get("seasonal_mean_month_hour")
    if seasonal_24:
        live_rows.append({"Horizon": "24h", "Input model": "Seasonal-mean baseline · (month, hour)", "N": seasonal_24["n"], "MAE (µg/m³)": round(seasonal_24["mae"], 2), "Within 1 category (%)": round(seasonal_24["within_1_category_pct"], 1), "Exact category (%)": round(seasonal_24["exact_category_accuracy_pct"], 1), "F1 ≥55.5": round(seasonal_24["f1_at_55_5"], 3), "Paired MAE difference 95% CI": "—"})
    st.dataframe(pd.DataFrame(live_rows).round(2), hide_index=True, width="stretch")
    st.caption("MAE difference is model minus baseline; a fully negative interval supports a lower model error. Full seasonal results: reports/live_source_decision.md.")
    if gate_rows.get("48h", {}).get("status") == "low_confidence":
        st.warning("48h is low confidence: no demonstrated improvement over the seasonal average on the 2024 hindcast; its paired 95% CI includes zero.")
    _render_openaq_comparison()
    _render_operational_record()
    st.subheader("Measured-input historical Set A model")
    st.caption("The results below describe the historical measured-Darussalam-input Set A model; these metrics are not the live weather/calendar scores.")
    published = _load_published_summary()
    horizon_tabs = st.tabs(["24 hours", "48 hours"])
    figure_names = [
        "05_shap_summary_24h.png", "06_shap_summary_48h.png",
        "07_feature_importance_24h_48h.png", "08_pred_vs_actual_24h.png",
        "09_pred_vs_actual_48h.png", "10_confusion_matrix_24h.png",
    ]
    for tab, horizon in zip(horizon_tabs, (24, 48), strict=True):
        with tab:
            hkey = f"{horizon}h"
            h = metrics["horizons"][hkey]
            decision = analysis["decision_report"][str(horizon)]
            common = h["test_shared_rows"]
            rows = []
            mapping = [
                ("LightGBM Set A", "lgbm_set_A", "lgbm_set_A"),
                ("Damped seasonal + anomaly", "damped_seasonal_anomaly", "damped_baseline"),
                ("Persistence", "persistence", None),
                ("Seasonal mean", "seasonal", None),
            ]
            for label, metric_key, decision_key in mapping:
                value = common["models"].get(metric_key, {})
                decision_entry = decision.get(decision_key, {}) if decision_key else {}
                f35 = decision_entry.get("t35_5", {}).get("f1")
                f55 = decision_entry.get("t55_5", {}).get("f1")
                within = decision_entry.get("within_one_cat")
                ci = value.get("mae_ci95", [None, None])
                rows.append({
                    "Model": label,
                    "MAE (µg/m³)": value.get("mae"),
                    "95% MAE CI": f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci[0] is not None else "—",
                    "RMSE (µg/m³)": value.get("rmse"),
                    "EPA accuracy (%)": value.get("epa_acc"),
                    "F1 ≥35.5 (%)": f35,
                    "F1 ≥55.5 (%)": f55,
                    "Within 1 category (%)": within,
                })
            always = published["always_positive"].get(str(horizon), {})
            rows.append({
                "Model": "Always-positive classifier (README)",
                "MAE (µg/m³)": None,
                "95% MAE CI": "—",
                "RMSE (µg/m³)": None,
                "EPA accuracy (%)": None,
                "F1 ≥35.5 (%)": always.get("f1_35_5"),
                "F1 ≥55.5 (%)": always.get("f1_55_5"),
                "Within 1 category (%)": None,
            })
            st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")

            base_rates = published["base_rates"]
            if base_rates:
                st.markdown("**Test/training base rates** (source: published README):")
                st.dataframe(pd.DataFrame([
                    {"Split": split.title(), "PM₂.₅ ≥35.5 (%)": rate["gt35_5"], "PM₂.₅ ≥55.5 (%)": rate["gt55_5"]}
                    for split, rate in base_rates.items()
                ]), hide_index=True, width="stretch")

            coverage = h["quantile_test_coverage"]
            st.markdown(f"**Conformal 10–90% coverage:** {coverage['overall_cov']:.1f}% overall · mean width {coverage['mean_width']:.1f} µg/m³ · delta +{h['quantile_cqr_delta']:.2f} µg/m³")
            st.dataframe(pd.DataFrame([
                {"Season": season, "Coverage (%)": value}
                for season, value in coverage["by_season"].items()
            ]), hide_index=True, width="stretch")
            st.caption(f"Shared test rows: {common['n']:,}. Classification decisions come from phase3_analysis.json.")
    with st.expander("Diagnostic figures"):
        available = [FIGURES_DIR / name for name in figure_names if (FIGURES_DIR / name).exists()]
        for path in available:
            st.image(str(path), caption=path.stem.replace("_", " ").title(), width="stretch")


def _render_about(context: dict) -> None:
    st.title("About / Data")
    st.caption("How forecasts are built, what the inputs mean, and where they can fail.")
    st.info(
        "**Start here.** This is a daily PM₂.₅ outlook from modeled Open-Meteo weather and calendar patterns; it is not a live local reading, official AQI, or a safe/unsafe verdict. **Expected accuracy:** the 24h daily mean had 20.52 µg/m³ MAE versus 23.76 for the seasonal baseline on the 2024 hindcast, but did not significantly beat it on 2023 validation. The 48h card shows the seasonal average because its backtest CI includes zero.\n\n"
        "**Three main limitations:** (1) results depend on weather-forecast quality; the standalone day-1 forecast proxy showed no improvement; (2) training truth comes from one Darussalam station, with no measured check in 2025–2026; (3) " + OCTOBER_RELIABILITY_NOTE + "."
    )
    if context.get("current_pm25") is not None:
        reading_ts = context.get("latest_timestamp") or context["now"]
        st.metric("Current CAMS PM₂.₅ modeled estimate (may differ from local readings)", f"{context['current_pm25']:.1f} µg/m³")
        st.caption(f"Display only; not used by the forecast model · valid {reading_ts:%d %b %Y, %H:%M} Asia/Dhaka.")
    st.subheader("Measured and modeled inputs")
    st.markdown("- **Measured training target and demo sample:** CAMS-BD Darussalam station, Mirpur, Dhaka. Attribution: Ansari and Rafi, [Mendeley Data DOI 10.17632/hwmzyh5w4w/1](https://data.mendeley.com/datasets/hwmzyh5w4w/1), CC BY 4.0. The bundled sample is historical, not live.\n- **Live outlook inputs:** Open-Meteo weather forecast variables and calendar features. The app makes one weather request per uncached page load. If that fails, it tries the latest timestamped `weather.json` from the GitHub `live-data` branch and checks the same two-hour freshness limit; the page labels which source supplied weather. Failures show sanitized HTTP status/reason diagnostics. PM₂.₅ inputs are not used by the deployed live model. An optional current CAMS PM₂.₅ value may be shown as a modeled estimate, may differ from what you see, and is display-only. Attribution: Open-Meteo and CAMS [API documentation](https://open-meteo.com/en/docs/air-quality-api). The separate Dhaka-district CAMS source used only for PM feature experiments is Rahman et al., [Mendeley Data](https://data.mendeley.com/datasets/htz4fhttr4/1), CC BY 4.0.\n- **Weather during training:** Open-Meteo Archive API default Best Match. The cache was incorrectly named and documented as ERA5 because the request omitted `models=era5`; it is not an explicit ERA5-only series. The app uses Open-Meteo forecast weather, with past-side and forecast values aligned to local hour-ending rows.\n- **Historical measured input:** AirNowTech Embassy Dhaka `DK1010001` is retired; transmission stopped in March 2025.")
    st.subheader("Forecast and interval method")
    st.markdown("- Each calendar-day forecast averages 24 hourly predictions; day parts are night 00–05, morning 06–11, afternoon 12–17, and evening 18–23 (Asia/Dhaka).\n- Daily MAE is not comparable with hourly MAE because averaging 24 hours makes the daily target smoother.\n- The 2024 24h test CI is below zero at the checked 01:00 and 15:00 visit-time weather mixes. The 2023 validation CI includes zero at both times; Previous Runs data are incomplete for 2023 and the standalone day-1 proxy showed no improvement. Forecast skill therefore depends on weather forecast quality. On the complete Historical Forecast source, 24h daily MAE was 25.15 vs 30.24 µg/m³ in 2023 (paired 95% CI −8.44 to −1.96) and 20.52 vs 23.76 in 2024 (−6.40 to −0.36); 2024 was weaker, but not an obvious overall outlier in this two-year check.\n- The 48h model's 2024 CI includes zero, so the page shows a seasonal average for the day after tomorrow.\n- Daily 80% intervals were calibrated on 2023 aggregates. Other visit times use the nearer tested calibration and were not individually scored.\n- The 24h winter interval covered about 93% of 2024 cases, wider than the 80% target. " + OCTOBER_RELIABILITY_NOTE + ". October target dates show this limited-evidence note on the Forecast page.\n- There is no measured check in 2025–2026 and no comparison with CAMS's own operational forecast. The earlier zero difference with Historical Forecast came from both sources using Best Match.")
    st.caption("The typical 2024 likely range is about 100 µg/m³ wide and spans about 3 EPA categories.")
    try:
        live_metrics = _read_json(LIVE_METRICS_PATH)
        live_rows = []
        below_threshold = []
        for horizon in ("24h", "48h"):
            record = live_metrics["live_compatible_models"][horizon]
            delta = record["conformal_delta"]
            for split, key in (("2023 validation", "validation_conformal_coverage"), ("2024 test", "conformal_coverage_by_season")):
                coverage = record[key]
                for season, values in coverage.items():
                    rate = float(values["coverage_pct"])
                    live_rows.append({"Horizon": horizon, "Split": split, "Season": season,
                                      "Likely range (about 80%) coverage": f"{rate:.1f}%", "Conformal delta (µg/m³)": f"{delta:.2f}"})
                    if season in {"Winter", "Post-Monsoon"} and rate < 75.0:
                        below_threshold.append((horizon, split, season, rate))
        st.subheader("Underlying hourly-model interval coverage")
        st.caption("Per-hour quantile bounds before they are averaged into the daily cards; likely ranges target about 80% overall coverage and are calibrated on 2023 validation data. These hourly scores use the Archive API's historical Best Match inputs, not the forecast/past source mix scored in the daily table below. Post-monsoon means October only.")
        with st.expander("Hourly interval coverage by season"):
            st.dataframe(pd.DataFrame(live_rows), hide_index=True, width="stretch")
        if below_threshold:
            summary = "; ".join(f"{h} {season} ({split}): {rate:.1f}%" for h, split, season, rate in below_threshold)
            st.warning("Hourly likely-range coverage is more than five points below the 80% target for: " + summary + ". In 2024, October hourly coverage is under 70% at both horizons.")
        else:
            st.caption("No winter or post-monsoon hourly-model coverage is below 75% on validation or test.")
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("Deployed live-model interval coverage metrics could not be loaded.")
    try:
        daily_metrics = _read_json(ROOT_DIR / "reports" / "operational_daily_weather_validation.json")
        daily_rows = []
        for horizon in ("24h", "48h"):
            for visit in ("visit_01:00", "visit_15:00"):
                aggregate = daily_metrics["forecast_vs_past_mix"][visit]["horizons"][horizon]["daily_mean"]
                for split, label in (("2023_validation", "2023 validation"), ("2024_test", "2024 test")):
                    value = aggregate[split]
                    live = value["live_model"]
                    baseline = value["seasonal_mean_baseline"]
                    ci = value["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"]
                    daily_rows.append({
                        "Visit time": visit[6:], "Horizon": horizon, "Split": label,
                        "Days": value["n_days"],
                        "Daily MAE model / seasonal (µg/m³)": f"{live['mae_ug_m3']:.2f} / {baseline['mae_ug_m3']:.2f}",
                        "Exact category % model / seasonal": f"{live['exact_category_accuracy_pct']:.1f} / {baseline['exact_category_accuracy_pct']:.1f}",
                        "Within 1 category % model / seasonal": f"{live['within_1_category_pct']:.1f} / {baseline['within_1_category_pct']:.1f}",
                        "F1 ≥55.5 model / seasonal": f"{live['f1_at_daily_mean_ge_55_5']:.3f} / {baseline['f1_at_daily_mean_ge_55_5']:.3f}",
                        "Paired 95% CI ΔMAE": f"[{ci[0]:.2f}, {ci[1]:.2f}]",
                        "80% range coverage": f"{value['interval']['coverage_pct']:.1f}%",
                    })
        st.subheader("Daily outlook hindcast")
        st.caption("Daily MAE is not comparable with hourly MAE because averaging 24 hours makes the target smoother. The 2024 24h paired CI passes at 01:00 and 15:00 only; 2023 validation shows no significant gain at either visit time, and its Previous Runs archive is incomplete. The standalone day-1 proxy showed no improvement. Skill depends on forecast quality; 48h has no demonstrated improvement and is displayed as a seasonal average. Full day-part and seasonal results are in reports/operational_daily_weather_validation.md.")
        with st.expander("Daily outlook hindcast results"):
            st.dataframe(pd.DataFrame(daily_rows), hide_index=True, width="stretch")
        scorecard = daily_metrics["weather_source_scorecard_2024"]
        source_rows = []
        for label, source_key, horizon in (
            ("Explicit ERA5", "explicit_era5", "24h"), ("Explicit ERA5", "explicit_era5", "48h"),
            ("Historical Forecast", "historical_forecast", "24h"), ("Historical Forecast", "historical_forecast", "48h"),
            ("Previous Runs day-1 proxy", "previous_runs_day1_24h", "24h"),
            ("Previous Runs day-2 proxy", "previous_runs_day2_48h", "48h"),
        ):
            if source_key.startswith("previous_runs"):
                metric = scorecard[source_key]["daily_mean"]["2024_test"]
            else:
                metric = scorecard[source_key]["horizons"][horizon]["aggregates"]["daily_mean"]["2024_test"]
            ci = metric["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"]
            source_rows.append({"Weather input": label, "Horizon": horizon, "Days": metric["n_days"],
                                "Model MAE (µg/m³)": round(metric["live_model"]["mae_ug_m3"], 2),
                                "Paired CI vs seasonal baseline": f"[{ci[0]:.2f}, {ci[1]:.2f}]",
                                "80% coverage": round(metric["interval"]["coverage_pct"], 1)})
        for visit in ("visit_01:00", "visit_15:00"):
            for horizon in ("24h", "48h"):
                metric = scorecard["forecast_past_mixes"][visit][horizon]
                ci = metric["paired_weekly_block_bootstrap_95pct_ci_live_minus_seasonal_mae"]
                source_rows.append({"Weather input": f"Forecast/past mix at {visit[6:]}", "Horizon": horizon,
                                    "Days": metric["n_days"], "Model MAE (µg/m³)": round(metric["live_model"]["mae_ug_m3"], 2),
                                    "Paired CI vs seasonal baseline": f"[{ci[0]:.2f}, {ci[1]:.2f}]",
                                    "80% coverage": round(metric["interval"]["coverage_pct"], 1)})
        st.subheader("Weather-source sensitivity · 2024 daily mean")
        with st.expander("Weather-source sensitivity table"):
            st.dataframe(pd.DataFrame(source_rows), hide_index=True, width="stretch")
        st.caption("Each source's range delta was calibrated on 2023 validation data. Previous Runs day-1/day-2 proxies are about 24/48-hour leads; at the live forecast endpoint, future issue-time weather leads by 1–22 hours at a 01:00 visit and 1–8 hours at a 15:00 visit. Standalone Previous Runs has missing weather fields during 2023 calibration, while the tested mixes retain past-side inputs for non-future issue rows and all t−24h lags. See the operational validation report for source definitions and details.")
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("Daily-outlook backtest metrics could not be loaded.")
    try:
        historical_metrics = _read_json(METRICS_PATH)
        st.subheader("Historical station-input Set A coverage (not the live model; 10–90 quantile range)")
        for h in ("24h", "48h"):
            cov = historical_metrics["horizons"][h]["quantile_test_coverage"]
            by_season = ", ".join(f"{season}: {value:.1f}%" for season, value in cov["by_season"].items())
            st.write(f"**{h} station-input model test coverage:** {cov['overall_cov']:.1f}% overall; {by_season}; delta +{historical_metrics['horizons'][h]['quantile_cqr_delta']:.2f} µg/m³.")
    except (OSError, ValueError, KeyError):
        st.warning("Historical station-input coverage metrics could not be loaded.")
    st.subheader("Limitations")
    st.markdown("- CAMS Global is a broad model grid, not a monitor at Darussalam; local spikes and spatial differences can be missed.\n- Mendeley and Open-Meteo expose valid-time PM estimates but not per-row CAMS initialization/lead metadata. The alignment uses only values with valid timestamps at or before the issue time, but the historical API does not provide archived run vintages for a strict as-issued replay.\n- CAMS forecast errors vary by year; see the annual source error table in `reports/live_source_decision.md`.\n- Sudden pollution spikes above 400 µg/m³ are often underpredicted. The deployed live-model winter and post-monsoon coverage is shown above; historical station-input coverage is labeled separately.\n- The training target record has a Feb–Jun 2021 measurement gap and comes from one station.\n- Weather inputs are modeled; the forecast is not an official observation or a safe/unsafe health verdict.")
    st.subheader("Terms and updates")
    st.markdown(
        "- Open-Meteo's free API is **non-commercial use only**; see [Open-Meteo terms](https://open-meteo.com/en/terms). CAMS model data requires attribution.\n"
        "- The Model Performance page reads a precomputed OpenAQ comparison. Nearby monitors are different locations, not Darussalam validation. The refreshed snapshot contains 2026 data only (Feb 11–Dec 9), with complete, untruncated pagination and no 2023–2024 overlap with Darussalam.\n"
        "- AirGradient describes its outdoor monitors as low-cost, so those readings are indicative rather than reference-grade; OpenAQ does not state the exact device model. Histories are sparse, with most returned hours in November–December.\n"
        "- Pair-specific monitor means span 69.3–153.9 µg/m³. On shared hours, AirGradient-provider DPHI-C2AHR averages 136.2 µg/m³ versus 100.9 µg/m³ for Smart Air Bangladesh (1.35×; 35.3 µg/m³ gap). These networks disagree by tens of µg/m³, so absolute bias against any one monitor is not informative. Network and pooled paired day-clustered CIs use the same builder helper on hourly actual/model/baseline rows before report reduction; the checked-in snapshot keeps summaries only and cannot reproduce those CIs without the original row-level inputs.\n"
        "- Follow [OpenAQ terms and attribution](https://docs.openaq.org/about/terms) and each provider's license. AirNow archive data is historical only.\n"
        f"- Selected timestamp: **{context['now']:%Y-%m-%d %H:%M} Asia/Dhaka**. In demo mode this is the historical sample time, not the current time."
    )
    try:
        openaq_report = _read_json(ROOT_DIR / "reports" / "openaq_comparison.json")
        network_rows = []
        for horizon in ("24h", "48h"):
            for network, metric in (openaq_report.get("network_group_results", {}).get(horizon, {}).get("networks", {}) or {}).items():
                ci = metric["paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae"]
                network_rows.append({
                    "Network": network, "Horizon": horizon,
                    "Hours": metric["n_monitor_hours"], "Monitors": metric["n_monitors"],
                    "Model − baseline MAE (µg/m³)": metric["mae_difference_model_minus_baseline_ug_m3"],
                    "95% CI lower": ci[0], "95% CI upper": ci[1],
                })
        if network_rows:
            st.subheader("OpenAQ comparison by provider network")
            with st.expander("Network-level OpenAQ results"):
                st.dataframe(pd.DataFrame(network_rows), hide_index=True, width="stretch", column_config={
                    "Hours": st.column_config.NumberColumn("Hours", format="%d", width="small"),
                    "Monitors": st.column_config.NumberColumn("Monitors", format="%d", width="small"),
                    "Model − baseline MAE (µg/m³)": st.column_config.NumberColumn("Model − baseline MAE (µg/m³)", format="%.1f", width="medium"),
                    "95% CI lower": st.column_config.NumberColumn("95% CI lower", format="%.1f", width="small"),
                    "95% CI upper": st.column_config.NumberColumn("95% CI upper", format="%.1f", width="small"),
                })
            st.caption("Both networks support lower model MAE than the seasonal baseline at 24h; both 48h intervals include zero. The builder computed these CIs from paired hourly actual/model/baseline rows before saving summaries, using the same day-cluster bootstrap helper as the pooled result. The checked-in report has no raw hourly predictions or weather to recompute them.")
        robustness = openaq_report.get("local_cache_robustness", {})
        reproduction = robustness.get("pooled_snapshot_reproduction", {})
        reproduction_rows = []
        for label, snapshot in (("Current 9-monitor report", reproduction.get("current_9_monitor_snapshot", {})),
                                ("Earlier 7-monitor report", reproduction.get("earlier_7_monitor_snapshot", {}))):
            for horizon, metric in snapshot.items():
                ci = metric["paired_day_cluster_bootstrap_95pct_ci_model_minus_baseline_mae"]
                reproduction_rows.append({
                    "Snapshot": label, "Horizon": horizon,
                    "Hours": metric["n_monitor_hours"], "Monitors": metric["n_monitors"],
                    "Model − seasonal MAE (µg/m³)": metric["mae_difference_model_minus_baseline_ug_m3"],
                    "95% CI lower": ci[0], "95% CI upper": ci[1],
                })
        if reproduction_rows:
            st.subheader("Pooled snapshot reproduction check")
            with st.expander("Pooled snapshot results"):
                st.dataframe(pd.DataFrame(reproduction_rows), hide_index=True, width="stretch", column_config={
                    "Hours": st.column_config.NumberColumn("Hours", format="%d", width="small"),
                    "Monitors": st.column_config.NumberColumn("Monitors", format="%d", width="small"),
                    "Model − seasonal MAE (µg/m³)": st.column_config.NumberColumn("Model − seasonal MAE (µg/m³)", format="%.1f", width="medium"),
                    "95% CI lower": st.column_config.NumberColumn("95% CI lower", format="%.1f", width="small"),
                    "95% CI upper": st.column_config.NumberColumn("95% CI upper", format="%.1f", width="small"),
                })
            st.caption(f"The 7-monitor values match the historical report at commit {reproduction.get('earlier_snapshot_commit')}; this is snapshot verification, not a fresh historical weather-model rerun.")
        common = robustness.get("common_window", {})
        if common:
            dphi = common.get("networks", {}).get("AirGradient · DPHI-C2AHR", {})
            smart = common.get("networks", {}).get("Smart Air Bangladesh", {})
            common_start = common.get("window_start") or "n/a"
            common_end = common.get("window_end") or "n/a"
            st.write(
                f"Cache-only common window: {common_start[:10]} to {common_end[:10]} "
                f"({common.get('n_distinct_days', 0)} days; {common.get('n_shared_hour_timestamps', 0):,} shared hourly timestamps). "
                f"DPHI-C2AHR: {dphi.get('n_monitors', 0)} monitors / {dphi.get('n_monitor_hours', 0):,} monitor-hours; "
                f"Smart Air Bangladesh: {smart.get('n_monitors', 0)} / {smart.get('n_monitor_hours', 0):,}."
            )
            st.caption("No forecast comparison was calculated for this window: the local cache has no matching hourly 2026 weather or per-hour predictions. The bias-controlled check also needs hourly errors, so it is uncomputed rather than inferred from aggregate bias/MAE.")
        loo24 = robustness.get("leave_one_monitor_out", {}).get("24h", {})
        loo48 = robustness.get("leave_one_monitor_out", {}).get("48h", {})
        loo_rows = []
        for network, entries in loo24.items():
            other = {row["omitted_monitor"]: row for row in loo48.get(network, [])}
            for row in entries:
                counterpart = other.get(row["omitted_monitor"], {})
                loo_rows.append({
                    "Network": network, "Monitor left out": _openaq_display_monitor(row["omitted_monitor"]),
                    "Hours removed (%)": row["omitted_hour_share_pct"],
                    "Remaining hours": row["n_monitor_hours"],
                    "24h ΔMAE (µg/m³)": row["mae_difference_model_minus_baseline_ug_m3"],
                    "48h ΔMAE (µg/m³)": counterpart.get("mae_difference_model_minus_baseline_ug_m3"),
                })
        if loo_rows:
            with st.expander("Leave-one-monitor-out point estimates"):
                st.dataframe(pd.DataFrame(loo_rows), hide_index=True, width="stretch", column_config={
                    "Hours removed (%)": st.column_config.NumberColumn("Hours removed (%)", format="%.1f", width="small"),
                    "Remaining hours": st.column_config.NumberColumn("Remaining hours", format="%d", width="small"),
                    "24h ΔMAE (µg/m³)": st.column_config.NumberColumn("24h ΔMAE (µg/m³)", format="%.1f", width="small"),
                    "48h ΔMAE (µg/m³)": st.column_config.NumberColumn("48h ΔMAE (µg/m³)", format="%.1f", width="small"),
                })
                st.caption("All leave-one-out 24h point differences remain below zero in both networks. These are pooled point estimates; leave-one-out confidence intervals were not reconstructed from the aggregate report.")
        season_rows = []
        for horizon, seasons in robustness.get("smart_air_by_season", {}).items():
            for season, metric in seasons.items():
                season_rows.append({
                    "Network": "Smart Air Bangladesh", "Horizon": horizon, "Season": season,
                    "Hours": metric["n_monitor_hours"], "Days": metric["n_days"], "Monitors": metric["n_monitors"],
                    "Model MAE (µg/m³)": metric["model_mae_ug_m3"],
                    "Seasonal mean MAE (µg/m³)": metric["seasonal_mean_mae_ug_m3"],
                    "ΔMAE (µg/m³)": metric["mae_difference_model_minus_baseline_ug_m3"],
                })
        if season_rows:
            with st.expander("Smart Air Bangladesh results by season"):
                st.dataframe(pd.DataFrame(season_rows), hide_index=True, width="stretch", column_config={
                    "Hours": st.column_config.NumberColumn("Hours", format="%d", width="small"),
                    "Days": st.column_config.NumberColumn("Days", format="%d", width="small"),
                    "Monitors": st.column_config.NumberColumn("Monitors", format="%d", width="small"),
                    "Model MAE (µg/m³)": st.column_config.NumberColumn("Model MAE (µg/m³)", format="%.1f", width="small"),
                    "Seasonal mean MAE (µg/m³)": st.column_config.NumberColumn("Seasonal mean MAE (µg/m³)", format="%.1f", width="medium"),
                    "ΔMAE (µg/m³)": st.column_config.NumberColumn("ΔMAE (µg/m³)", format="%.1f", width="small"),
                })
                st.caption("Seasonal baseline MAE is recomputed from cached readings and the train-fitted month/hour means. Seasonal and leave-one-out values are point estimates; no confidence intervals are available in the local hourly-weather cache.")
    except (OSError, ValueError, KeyError, TypeError):
        st.info("OpenAQ network-level results are unavailable in this report snapshot.")


def _render_operational_record() -> None:
    st.subheader("Operational record")
    st.caption("Forecasts are compared with each monitor's own daily values; monitors are at different sites and AirGradient-provider devices are low-cost indicative sensors.")
    try:
        snapshot = _cached_ledger_frames()
    except Exception:
        st.info("Operational ledger temporarily unavailable. Please try again later.")
        return
    if snapshot.issued_state == "missing":
        st.info("No operational ledger data yet. The ledger branch or issued.csv is not available.")
        return
    if snapshot.issued_state == "empty":
        st.info("No operational ledger data yet. issued.csv is empty.")
        return
    if snapshot.issued_state != "ok":
        st.info("Operational ledger temporarily unavailable. Please try again later.")
        return
    issued, observed = snapshot.issued, snapshot.observed
    try:
        summary = issuance_summary(issued)
    except (KeyError, TypeError, ValueError):
        st.info("Operational ledger temporarily unavailable. Please try again later.")
        return
    counts = summary["status_counts"]
    st.caption(f"Forecasts issued: {summary['issued_count']} · issued: {counts.get('issued', 0)} · stale: {counts.get('stale', 0)} · weather failed: {counts.get('weather_failed', 0)} · inference failed: {counts.get('inference_failed', 0)}.")
    st.caption(f"Forecasts that used a snapshot more than 2 hours old: {summary['aged_snapshot_count']} · model or parsing failures: {counts.get('inference_failed', 0)}.")
    delays = summary["delay_counts"]
    st.caption(f"Delay up to 3h: {delays['up_to_3h']} · 3–8h: {delays['3_to_8h']} · above 8h: {delays['above_8h']} · missed slots: {summary['missed_slot_count']}.")
    if delays["unknown"]:
        st.caption(f"Forecasts with unknown delay: {delays['unknown']}.")
    last = summary["last_issued_local"]
    st.caption(f"Last issued forecast: {last or 'none'} · Asia/Dhaka.")
    if snapshot.observed_state != "ok":
        if snapshot.observed_state in ("missing", "empty"):
            st.info("Collecting scored days. observed.csv is not available yet.")
        else:
            st.info("Scoring data temporarily unavailable. Please try again later.")
        return
    try:
        report = report_from_frames(issued, observed)
    except (KeyError, TypeError, ValueError):
        st.info("Scoring data temporarily unavailable. Please try again later.")
        return
    for horizon in ("24h", "48h"):
        st.markdown(f"**{horizon} forecast**")
        rows = []
        for slot, section in report.get("horizons", {}).get(horizon, {}).items():
            pooled = section["summaries"].get("pooled", {})
            ci = pooled.get("paired_day_clustered_95pct_ci")
            if pooled.get("status") != "ready":
                st.caption(f"{slot} · {pooled.get('days_scored', 0)} scored days · collecting (at least 30 required).")
                continue
            rows.append({
                "Visit slot": slot,
                "Days scored": pooled.get("days_scored", 0),
                "Status": pooled.get("status", "collecting"),
                "Model − seasonal MAE (µg/m³)": pooled.get("mae_difference_model_minus_seasonal"),
                "Paired day-clustered 95% CI": f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "collecting",
                "Headline forecasts": section.get("headline_count", 0),
                "Late forecasts": section.get("late_count", 0),
                "Missed slots": section.get("missed_slot_count", 0),
                "Excluded after target started": section.get("excluded_after_target_count", 0),
                "Missing forecast rows": section.get("missing_forecast_count", 0),
            })
            if pooled.get("status") == "ready" and section.get("coverage_by_month"):
                coverage = pd.DataFrame(section["coverage_by_month"])
                st.caption(f"{slot} range coverage by month")
                st.dataframe(coverage.rename(columns={"month": "Month", "days": "Days", "monitor_days": "Monitor-days", "coverage_pct": "Range coverage (%)", "flag": "Note"}), hide_index=True, width="stretch")
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Results are not meaningful until at least 30 distinct target days are scored. Monthly coverage flags months with fewer than 20 scored days. Monitor values are different sites from Darussalam; they are not reference-grade ground truth.")


def render_page(page: str, context: dict) -> None:
    if page == "Forecast":
        _render_forecast(context)
    elif page == "History Explorer":
        _render_history()
    elif page == "Model Performance":
        _render_performance()
    else:
        _render_about(context)
