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
    fetch_openmeteo_cams_pm25,
    fetch_openmeteo_weather,
    freshness_state,
    latest_valid_reading,
    load_bundled_demo_pm25,
    load_bundled_demo_weather,
    placeholder_demo_pm25,
)
from app.inference import forecast_at, live_models_gate_passed, load_live_models, load_models, seasonal_baseline_forecast
from src.config import EPA_PM25_CATEGORIES, FIGURES_DIR, ROOT_DIR
from src.features.build_features import pm25_to_epa_category

APP_DATA_DIR = ROOT_DIR / "app" / "data"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"
LIVE_METRICS_PATH = ROOT_DIR / "models" / "live_metrics.json"
ANALYSIS_PATH = ROOT_DIR / "models" / "phase3_analysis.json"
README_PATH = ROOT_DIR / "README.md"


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_cams_pm25(now_label: pd.Timestamp) -> pd.DataFrame:
    return fetch_openmeteo_cams_pm25(now_label)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_weather() -> pd.DataFrame:
    return fetch_openmeteo_weather()


def _now_label() -> pd.Timestamp:
    """Return the current naive Asia/Dhaka hour-ending label used by training."""
    return pd.Timestamp(datetime.now(ZoneInfo("Asia/Dhaka")).replace(tzinfo=None)).floor("h")


def _seasonal_fallback_context(now_label: pd.Timestamp, pm: pd.DataFrame, latest_ts, latest_value, age_hours, warning: str) -> dict:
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
        "source_warnings": [warning, "Forecasts below use train-fitted month/hour seasonal averages, not the live model."],
        "weather_error": None,
        "baseline_forecasts": {f"{h}h": seasonal_baseline_forecast(now_label, h) for h in (24, 48)},
    }


def get_forecast_context() -> dict:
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
    try:
        weather = _cached_weather()
        usable = weather.loc[weather.index <= now_label]
        usable = usable.loc[pd.to_numeric(usable.get("era5_temp", pd.Series(index=usable.index, dtype=float)), errors="coerce").notna()]
        newest_weather = usable.index.max() if not usable.empty else None
        if newest_weather is None:
            raise ValueError("No usable weather forecast values at or before the current hour")
    except Exception as exc:
        return _seasonal_fallback_context(
            now_label, empty_pm, None, None, None,
            f"Open-Meteo weather input unavailable ({type(exc).__name__}); showing the seasonal baseline.",
        )

    weather_age = max(0.0, (now_label - newest_weather).total_seconds() / 3600)
    try:
        pm = _cached_cams_pm25(now_label)
        latest_pm_ts, latest_pm_value = latest_valid_reading(pm)
    except Exception:
        pm, latest_pm_ts, latest_pm_value = empty_pm, None, None
    if weather_age > 2:
        return _seasonal_fallback_context(
            now_label, pm, latest_pm_ts, latest_pm_value, weather_age,
            f"Newest model weather is {weather_age:.1f} hours old, over the 2-hour limit; showing the seasonal baseline.",
        )
    warnings = []
    if latest_pm_value is None:
        warnings.append("Optional current CAMS PM₂.₅ estimate is unavailable; forecasts do not use it.")
    return {"pm": pm, "weather": weather, "now": now_label,
            "latest_timestamp": latest_pm_ts, "current_pm25": latest_pm_value,
            "age_hours": weather_age, "weather_age_hours": weather_age,
            "freshness": "fresh", "source": "Open-Meteo weather forecast + calendar; PM₂.₅ not used",
            "is_demo": False, "baseline_fallback": False, "source_warnings": warnings,
            "weather_error": None}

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


def _render_openaq_comparison() -> None:
    """Optional external check; OpenAQ values are never used as forecast inputs."""
    from app.openaq_validation import get_openaq_api_key, run_openaq_comparison

    st.subheader("Optional OpenAQ monitor comparison")
    st.caption(
        "Checks up to two nearby hourly PM₂.₅ monitors within 25 km of Darussalam against the live model for 2025 onward. "
        "Nearby readings are from other locations and are not used to build forecasts."
    )
    if not get_openaq_api_key():
        st.info("Not configured. Add OPENAQ_API_KEY in Streamlit app settings → Secrets, then reload this page to enable the comparison.")
        return
    if st.button("Run OpenAQ comparison", key="run_openaq_comparison"):
        with st.spinner("Checking the closest monitor sites and comparing their hourly history…"):
            try:
                st.session_state["openaq_comparison_result"] = run_openaq_comparison(get_openaq_api_key())
                st.session_state.pop("openaq_comparison_error", None)
            except Exception as exc:
                # Keep response details out of the UI; request exceptions can contain request metadata.
                st.session_state["openaq_comparison_error"] = type(exc).__name__
                st.session_state.pop("openaq_comparison_result", None)
    if st.session_state.get("openaq_comparison_error"):
        st.warning(f"OpenAQ comparison could not be completed ({st.session_state['openaq_comparison_error']}). Check the key and try again later.")
    result = st.session_state.get("openaq_comparison_result")
    if not result:
        return
    if result.get("status") != "ok":
        st.info("No usable hourly PM₂.₅ data was returned from nearby OpenAQ monitors.")
        return
    st.caption(f"Search radius: {result['radius_km']:.0f} km · checked up to {result.get('locations_inspected', 0)} nearby locations · query window: {result['comparison_period']} · OpenAQ's radius search is capped at 25 km. Actual history coverage depends on each monitor.")
    rows = []
    for location in result["locations"]:
        rows.append({
            "Monitor": location["location"], "Distance (km)": location["distance_km"],
            "Latest reading time": location["latest_measurement"], "Units": location["units"],
            "Sensor history begins (OpenAQ)": location.get("sensor_history_start", "Not supplied by OpenAQ"),
            "First returned hour in query": location.get("first_returned_hour", "Rerun comparison to retrieve"),
            "Hourly records in query": location["hourly_rows_2025_2026"],
            "Provider": location["provider"], "Source attribution": location["source_attribution"],
            "License": location["license"],
        })
        for horizon in ("24h", "48h"):
            comparison = location.get("comparison", {}).get(horizon)
            if comparison:
                st.markdown(f"**{location['location']} · {horizon} outlook comparison** (different site from Darussalam)")
                st.write(
                    f"N={comparison['n']:,} · MAE {comparison['mae']:.1f} µg/m³ · "
                    f"bias (model − monitor) {comparison['bias_model_minus_monitor']:+.1f} µg/m³ · "
                    f"correlation {comparison['correlation']:.2f}" if comparison["correlation"] is not None else
                    f"N={comparison['n']:,} · MAE {comparison['mae']:.1f} µg/m³ · "
                    f"bias (model − monitor) {comparison['bias_model_minus_monitor']:+.1f} µg/m³ · correlation unavailable"
                )
                if comparison.get("by_season"):
                    seasonal = pd.DataFrame([
                        {"Season": season, "N": values["n"], "MAE (µg/m³)": values["mae"],
                         "Bias (µg/m³)": values["bias_model_minus_monitor"], "Correlation": values["correlation"]}
                        for season, values in comparison["by_season"].items()
                    ])
                    st.dataframe(seasonal, hide_index=True, width="stretch")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Hourly values are OpenAQ hourly averages. Provider, source attribution, and license are shown as supplied by OpenAQ; follow both OpenAQ's terms and the provider's terms. [OpenAQ terms and attribution](https://docs.openaq.org/about/terms).")


def _render_forecast(context: dict) -> None:
    st.title("Dhaka air outlook")
    st.caption("Expected PM₂.₅ range for tomorrow and 48 hours ahead. This outlook does not use today's measured readings.")
    ts = context["now"]
    if context.get("baseline_fallback"):
        st.warning("SEASONAL BASELINE MODE · Weather data is unavailable or more than two hours old. These are seasonal averages, not model forecasts.")
    elif context["is_demo"]:
        st.warning(f"DEMO MODE · {context['source']}. Sample timestamp: {ts.strftime('%d %b %Y, %H:%M')} Asia/Dhaka. This is not a current outlook.")
    else:
        st.caption(f"Weather data age: {context.get('weather_age_hours', context['age_hours']):.1f} hours · PM₂.₅ readings are not model inputs.")

    if context.get("current_pm25") is not None:
        reading_ts = context.get("latest_timestamp") or ts
        with st.container(key="current_estimate"):
            st.metric("Current CAMS PM₂.₅ modeled estimate, may differ from what you see", f"{context['current_pm25']:.1f} µg/m³")
            st.caption(f"Modeled estimate, may differ from what you see · valid {reading_ts.strftime('%d %b %Y, %H:%M')} Asia/Dhaka. Not used by the forecast model.")
    for warning in context.get("source_warnings", []):
        st.info(warning)

    if context.get("baseline_fallback"):
        forecasts = context["baseline_forecasts"]
    else:
        try:
            live_models = None if context["is_demo"] else load_live_models()
            output = forecast_at(context["pm"], context["weather"], ts,
                                 models=live_models if live_models is not None else load_models())
            forecasts = output["forecasts"]
            for warning in output["warnings"]:
                st.warning(warning)
        except Exception as exc:
            st.error(f"Outlook could not be computed: {type(exc).__name__}: {exc}")
            return

    columns = st.columns(2)
    for col, horizon in zip(columns, ("24h", "48h"), strict=True):
        forecast = forecasts[horizon]
        with col.container(key=f"forecast_{horizon}"):
            if context.get("baseline_fallback"):
                st.subheader("Expected range for tomorrow" if horizon == "24h" else "Expected range for 48 hours ahead")
                st.metric("Seasonal average", f"{forecast['point']:.1f} µg/m³")
                st.caption("Train-fitted month/hour average; no model interval available.")
            else:
                st.subheader("Expected range for tomorrow" if horizon == "24h" else "Expected range for 48 hours ahead")
                with st.container(key=f"confidence_{horizon}"):
                    if context["is_demo"]:
                        st.info("Historical demo forecast; live confidence gate does not apply.")
                    elif horizon == "24h" and forecast.get("confidence_status") == "passed":
                        st.success("Passed the 2024 paired-CI gate against the best available baseline.")
                    elif horizon == "48h" and forecast.get("confidence_status") == "low_confidence":
                        st.warning("Low confidence: the 2024 paired CI includes zero, so improvement over the seasonal average is not demonstrated.")
                    else:
                        st.info("Confidence was not assessed for this model.")
                st.metric("Expected PM₂.₅", f"{forecast['point']:.1f} µg/m³")
                st.write(f"Likely range (about 80%): **{forecast['q10']:.1f}–{forecast['q90']:.1f} µg/m³**")
                if forecast["target_timestamp"].month == 10:
                    october_pct = {"24h": 66.8, "48h": 68.9}[horizon]
                    st.warning(f"Coverage was lower in October 2024, a single-year observation: {october_pct:.1f}% for this horizon. October is the post-monsoon month in this app.")
            st.caption(f"Target time: {forecast['target_timestamp'].strftime('%a, %d %b %Y · %H:%M')} Asia/Dhaka")

    st.info("This is an outlook from modeled weather and calendar patterns. It does not use today's measured PM₂.₅ readings and does not give a safe/unsafe verdict. Conditions at a monitor or your location may differ.")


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
            {"Horizon": horizon, "Input model": "Weather/calendar-only LightGBM", "N": model["n"], "MAE (µg/m³)": model["mae"], "Within 1 category (%)": model["within_1_category_pct"], "Exact category (%)": model["exact_category_accuracy_pct"], "F1 ≥55.5": model["f1_at_55_5"], "Paired MAE difference 95% CI": f"[{ci[0]:.2f}, {ci[1]:.2f}]"},
            {"Horizon": horizon, "Input model": baseline_label, "N": baseline["n"], "MAE (µg/m³)": baseline["mae"], "Within 1 category (%)": baseline["within_1_category_pct"], "Exact category (%)": baseline["exact_category_accuracy_pct"], "F1 ≥55.5": baseline["f1_at_55_5"], "Paired MAE difference 95% CI": "—"},
        ])
    st.dataframe(pd.DataFrame(live_rows), hide_index=True, width="stretch")
    st.caption("MAE difference is model minus baseline; a fully negative interval supports a lower model error. Full seasonal results: reports/live_source_decision.md.")
    if gate_rows.get("48h", {}).get("status") == "low_confidence":
        st.warning("48h is low confidence: no demonstrated improvement over the seasonal average on the 2024 hindcast; its paired 95% CI includes zero.")
    _render_openaq_comparison()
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
                    "95% MAE CI": f"[{ci[0]}, {ci[1]}]" if ci[0] is not None else "—",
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
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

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
    st.subheader("Measured and modeled inputs")
    st.markdown("- **Measured training target and demo sample:** CAMS-BD Darussalam station, Mirpur, Dhaka. Attribution: Ansari and Rafi, [Mendeley Data DOI 10.17632/hwmzyh5w4w/1](https://data.mendeley.com/datasets/hwmzyh5w4w/1), CC BY 4.0. The bundled sample is historical, not live.\n- **Live outlook inputs:** Open-Meteo weather forecast variables and calendar features. PM₂.₅ inputs are not used by the deployed live model. An optional current CAMS PM₂.₅ value may be shown as a modeled estimate, may differ from what you see, and is display-only. Attribution: Open-Meteo and CAMS [API documentation](https://open-meteo.com/en/docs/air-quality-api). The separate Dhaka-district CAMS source used only for PM feature experiments is Rahman et al., [Mendeley Data](https://data.mendeley.com/datasets/htz4fhttr4/1), CC BY 4.0.\n- **Weather during training:** ERA5 values; live weather variables use the corresponding Open-Meteo forecast fields, aligned to local hour-ending rows.\n- **Historical measured input:** AirNowTech Embassy Dhaka `DK1010001` is retired; transmission stopped in March 2025.")
    st.subheader("Forecast and interval method")
    st.markdown("The deployed models use weather and calendar features only. The displayed **Likely range (about 80%)** uses conformal calibration fitted on 2023 validation data. Freshness is checked against the weather data used by the model: if the newest usable value is more than two hours old, or the weather API fails, the app shows a labeled train-fitted seasonal baseline. The 24h model passes the paired 2024 weekly-block CI gate; 48h remains low confidence. Validation is limited to the 2024 hindcast, with no measured check for 2025–2026 and no comparison with CAMS's own operational forecast. In this app, post-monsoon means October only. Coverage was lower in October 2024, a single-year observation (66.8% at 24h and 68.9% at 48h). Details are in `models/live_metrics.json` and `reports/live_source_decision.md`.")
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
        st.subheader("Deployed live-model interval coverage")
        st.caption("Weather/calendar-only models; likely ranges target about 80% overall coverage, calibrated on 2023 validation data. The 2024 values are the held-out test. Delta is fixed per horizon. Post-monsoon means October only.")
        st.dataframe(pd.DataFrame(live_rows), hide_index=True, width="stretch")
        if below_threshold:
            summary = "; ".join(f"{h} {season} ({split}): {rate:.1f}%" for h, split, season, rate in below_threshold)
            st.warning("Likely-range coverage is more than five points below the 80% target for: " + summary + ". In 2024, October coverage is under 70% at both horizons.")
        else:
            st.caption("No winter or post-monsoon live-model coverage is below 75% on validation or test.")
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("Deployed live-model interval coverage metrics could not be loaded.")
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
    st.markdown("Open-Meteo's free API is **non-commercial use only**; see [Open-Meteo terms](https://open-meteo.com/en/terms). CAMS model data attribution is required. Optional OpenAQ monitor comparisons use data from other sites; [OpenAQ terms and attribution](https://docs.openaq.org/about/terms) and the monitor provider's license apply. AirNow archive data is historical only.\n\nThe timestamp currently selected is **" + context["now"].strftime("%Y-%m-%d %H:%M") + " Asia/Dhaka**. When demo data is shown, this is the historical sample time, not the current time.")


def render_page(page: str, context: dict) -> None:
    if page == "Forecast":
        _render_forecast(context)
    elif page == "History Explorer":
        _render_history()
    elif page == "Model Performance":
        _render_performance()
    else:
        _render_about(context)
