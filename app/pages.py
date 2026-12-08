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
        pm, description = placeholder_demo_pm25(now_label), "synthetic offline preview"
        source_meta = {"source": description, "is_demo": True, "warnings": ["Offline preview mode is enabled."]}
    elif not live_models_gate_passed():
        pm, description = load_bundled_demo_pm25(now_label)
        source_meta = {
            "source": description, "is_demo": True,
            "warnings": ["The 24-hour CAMS model did not pass its 2024 paired-CI gate; showing historical demo mode."],
        }
    else:
        try:
            pm = _cached_cams_pm25(now_label)
            latest_ts, latest_value = latest_valid_reading(pm)
            if latest_ts is None or latest_value is None:
                raise ValueError("Open-Meteo CAMS Global returned no valid PM2.5 value")
        except Exception as exc:
            empty_pm = pd.DataFrame(columns=["pm25", "status"], index=pd.DatetimeIndex([], name="timestamp"))
            return _seasonal_fallback_context(
                now_label, empty_pm, None, None, None,
                f"Open-Meteo CAMS input unavailable ({type(exc).__name__}); using the seasonal baseline.",
            )
        age_hours = max(0.0, (now_label - latest_ts).total_seconds() / 3600)
        if age_hours > 2:
            return _seasonal_fallback_context(
                now_label, pm, latest_ts, latest_value, age_hours,
                f"Newest modeled CAMS value is {age_hours:.1f} hours old, over the 2-hour limit; using the seasonal baseline.",
            )
        source_meta = {"source": "Open-Meteo CAMS Global modeled PM2.5", "is_demo": False, "warnings": []}

    latest_ts, latest_value = latest_valid_reading(pm)
    if latest_ts is None or latest_value is None:
        pm = placeholder_demo_pm25(now_label)
        latest_ts, latest_value = latest_valid_reading(pm)
        source_meta = {"source": "synthetic placeholder", "is_demo": True, "warnings": ["No usable PM2.5 reading was available."]}
    age_hours = max(0.0, (now_label - latest_ts).total_seconds() / 3600)
    state = "demo" if source_meta["is_demo"] else freshness_state(age_hours)
    weather_error = None
    if state == "demo" and source_meta["source"] == "bundled measured demo sample":
        try:
            weather = load_bundled_demo_weather()
            if weather.empty:
                weather_error = "Weather for the bundled historical demo sample is unavailable."
        except (OSError, ValueError, KeyError, pd.errors.ParserError):
            weather = empty_weather()
            weather_error = "Weather for the bundled historical demo sample could not be loaded."
    elif state != "stale":
        try:
            weather = _cached_weather()
        except Exception as exc:
            return _seasonal_fallback_context(
                now_label, pm, latest_ts, latest_value, age_hours,
                f"Open-Meteo weather API unavailable ({type(exc).__name__}); using seasonal baseline forecasts.",
            )
    else:
        weather = empty_weather()
        weather_error = "Forecast suppressed because the newest live PM2.5 reading is more than 24 hours old."
    return {
        "pm": pm, "weather": weather, "now": latest_ts, "latest_timestamp": latest_ts,
        "current_pm25": latest_value, "age_hours": age_hours, "freshness": state,
        "source": source_meta["source"], "is_demo": source_meta["is_demo"],
        "baseline_fallback": False, "source_warnings": source_meta.get("warnings", []),
        "weather_error": weather_error,
    }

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


def _render_forecast(context: dict) -> None:
    st.title("Dhaka air forecast")
    st.caption("Hourly PM₂.₅ outlook for Darussalam, Mirpur · CAMS modeled input · 24h and 48h estimates")
    ts = context["now"]
    timestamp_text = ts.strftime("%d %b %Y, %H:%M")
    if context.get("baseline_fallback"):
        latest = context.get("latest_timestamp")
        age = "API unavailable" if latest is None else f"newest modeled CAMS value is {context['age_hours']:.1f} hours old"
        st.warning(f"SEASONAL BASELINE MODE · {age}. Forecasts below are month/hour averages, not live-model forecasts.")
    elif context["is_demo"]:
        st.warning(f"DEMO MODE · {context['source']}. Sample timestamp: {timestamp_text} (Asia/Dhaka hour-ending label). The values below are historical demo model outputs, not current forecasts or live readings.")
    elif context["freshness"] == "stale":
        st.error(f"STALE MODELED INPUT · Latest CAMS value is {context['age_hours']:.1f} hours old. Forecasts are hidden. Last timestamp: {timestamp_text}.")
    elif context["freshness"] == "delayed":
        st.warning(f"Delayed reading · Latest reading is {context['age_hours']:.1f} hours old. The t+24h forecast is about {max(0, 24-context['age_hours']):.0f} hours ahead of now.")
    else:
        st.success(f"Latest modeled PM₂.₅: {timestamp_text} · {context['age_hours']:.1f} hours old · Source: {context['source']}")

    if context["current_pm25"] is None:
        st.info("Current modeled PM₂.₅ is unavailable. A seasonal baseline forecast is shown below.")
    else:
        current_name, current_color, _ = pm25_to_epa_category(context["current_pm25"])
        reading_ts = context.get("latest_timestamp") or ts
        current_label = "LAST MODELED CAMS PM₂.₅" if context.get("baseline_fallback") else ("LATEST DEMO PM₂.₅" if context["is_demo"] else "LATEST MODELED CAMS PM₂.₅")
        st.markdown(
            f"<div class='current-card' style='border-left:8px solid {current_color}'>"
            f"<div class='eyebrow'>{current_label}</div>"
            f"<div class='current-value'>{context['current_pm25']:.1f}<span> µg/m³</span></div>"
            f"<div class='category-label'>{current_name} · {reading_ts.strftime('%d %b %Y, %H:%M')}</div></div>",
            unsafe_allow_html=True,
        )

    if context.get("baseline_fallback"):
        output = {"forecasts": context["baseline_forecasts"], "warnings": []}
    else:
        try:
            live_models = None if context["is_demo"] else load_live_models()
            output = forecast_at(
                context["pm"], context["weather"], ts,
                models=live_models if live_models is not None else load_models(),
            )
        except Exception as exc:
            st.error(f"Forecast could not be computed: {type(exc).__name__}: {exc}")
            return
    if context["weather_error"]:
        st.warning(context["weather_error"])
    for warning in context["source_warnings"] + output["warnings"]:
        st.warning(warning)

    columns = st.columns(2)
    for col, horizon in zip(columns, ("24h", "48h"), strict=True):
        forecast = output["forecasts"][horizon]
        target_label = forecast["target_timestamp"].strftime("%a, %d %b %Y · %H:%M")
        st.markdown(
            f"<style>.st-key-forecast_{horizon} {{ border-top: 5px solid {forecast['color']} !important; }}</style>",
            unsafe_allow_html=True,
        )
        with col.container(key=f"forecast_{horizon}"):
            if context.get("baseline_fallback"):
                st.subheader(f"{horizon} seasonal baseline")
            elif horizon == "48h" and forecast.get("confidence_status") == "low_confidence":
                st.subheader(f"{horizon} model estimate · low confidence")
                st.warning("No demonstrated improvement over the seasonal average on the 2024 hindcast.")
            else:
                st.subheader(f"{'Demo ' if context['is_demo'] else ''}{horizon} model estimate")
            st.caption(f"Forecast for {target_label} (Asia/Dhaka hour-ending)")
            st.markdown(f"<div class='forecast-number'>{forecast['point']:.1f}<small> µg/m³</small></div>", unsafe_allow_html=True)
            if context.get("baseline_fallback"):
                st.markdown(f"**{forecast['category']}** · train-fitted seasonal mean (month/hour)")
            else:
                st.markdown(f"**{forecast['category']}** · {forecast['q10']:.1f}–{forecast['q90']:.1f} µg/m³ (10–90% interval)")
            if forecast["alert"]:
                st.error(f"Unhealthy alert threshold reached (≥{EPA_PM25_CATEGORIES[3][1]:.1f} µg/m³).")
            denominator = forecast.get("q90", forecast["point"])
            st.progress(float(np.clip(forecast["point"] / max(denominator, 1.0), 0.0, 1.0)))
            if context.get("baseline_fallback"):
                pass
            elif forecast.get("could_reach_category"):
                st.warning(f"Could reach {forecast['could_reach_category']} within the interval.")
            else:
                st.caption("The upper interval endpoint stays in the headline category.")
            st.write(forecast["advice"])

    if context.get("baseline_fallback"):
        st.info("These are historical train-fitted seasonal averages used because current modeled CAMS input is unavailable or too old. They are not current readings or model forecasts.")
    elif context["is_demo"]:
        st.info("These estimates use a historical sample from the measured Darussalam station record. They do not describe current Dhaka conditions.")
    else:
        st.info("Live forecasts use modeled Open-Meteo CAMS Global PM₂.₅, calibrated to measured Darussalam targets. This is a grid estimate, not a live monitor reading; local station conditions can differ.")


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
    st.caption("Held-out 2024 results. The live forecast uses the separate modeled-CAMS results below.")
    try:
        metrics = _read_json(METRICS_PATH)
        live_metrics = _read_json(LIVE_METRICS_PATH)
        analysis = _read_json(ANALYSIS_PATH)
    except (OSError, ValueError) as exc:
        st.error(f"Saved performance reports could not be loaded: {exc}")
        return
    st.subheader("Live modeled CAMS input — 2024 test")
    st.caption("Same issue-time rows for each model/baseline pair; CAMS grid values are modeled estimates, not Darussalam observations.")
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
            {"Horizon": horizon, "Input model": "CAMS-input LightGBM", "N": model["n"], "MAE (µg/m³)": model["mae"], "Within 1 category (%)": model["within_1_category_pct"], "F1 ≥55.5": model["f1_at_55_5"], "Paired MAE difference 95% CI": f"[{ci[0]:.2f}, {ci[1]:.2f}]"},
            {"Horizon": horizon, "Input model": baseline_label, "N": baseline["n"], "MAE (µg/m³)": baseline["mae"], "Within 1 category (%)": baseline["within_1_category_pct"], "F1 ≥55.5": baseline["f1_at_55_5"], "Paired MAE difference 95% CI": "—"},
        ])
    st.dataframe(pd.DataFrame(live_rows), hide_index=True, width="stretch")
    st.caption("MAE difference is model minus baseline; a fully negative interval supports a lower model error. Full seasonal results: reports/live_source_decision.md.")
    if gate_rows.get("48h", {}).get("status") == "low_confidence":
        st.warning("48h is low confidence: no demonstrated improvement over the seasonal average on the 2024 hindcast; its paired 95% CI includes zero.")
    st.subheader("Measured-input historical Set A model")
    st.caption("The results below describe the original measured-Darussalam-input model; they are not the live CAMS-input scores.")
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
    st.markdown("- **Measured training target and demo sample:** CAMS-BD Darussalam station, Mirpur, Dhaka. Attribution: Ansari and Rafi, [Mendeley Data DOI 10.17632/hwmzyh5w4w/1](https://data.mendeley.com/datasets/hwmzyh5w4w/1), CC BY 4.0. The bundled demo sample is historical, not live.\n- **Live modeled PM₂.₅ input:** Open-Meteo CAMS Global at its returned grid cell near Darussalam; it is an approximately 45 km model grid estimate, not a local monitor measurement. The separate live-compatible models were trained on Dhaka CAMS/ERA5 inputs and tested against Darussalam targets. Attribution: Rahman et al., [Mendeley Data DOI 10.17632/htz4fhttr4.1](https://data.mendeley.com/datasets/htz4fhttr4/1), CC BY 4.0; cite Open-Meteo and CAMS as described in their [API documentation](https://open-meteo.com/en/docs/air-quality-api).\n- **Historical measured input:** AirNowTech Embassy Dhaka `DK1010001` is retired; transmission stopped in March 2025.\n- **Weather:** ERA5 variables are used for model training; the live app uses corresponding Open-Meteo forecast variables, aligned to local hour-ending rows.")
    st.subheader("Forecast and interval method")
    st.markdown("Historical demo forecasts use the measured-input Set A model. Live forecasts use the separate CAMS-input models (`models/live_24h.joblib` and `models/live_48h.joblib`) with conformal 10–90% intervals calibrated on 2023 validation data. A horizon is marked demonstrated only when its paired 2024 weekly-block 95% CI against the best live-available baseline is below zero: 24h passes; 48h is low confidence with no demonstrated improvement over the seasonal average. If the newest CAMS value is more than two hours old, or either Open-Meteo API fails, the app shows the train-fitted seasonal baseline, clearly labelled, instead of model forecasts. Details are in `models/live_metrics.json` and `reports/live_source_decision.md`.")
    try:
        metrics = _read_json(METRICS_PATH)
        for h in ("24h", "48h"):
            cov = metrics["horizons"][h]["quantile_test_coverage"]
            by_season = ", ".join(f"{season}: {value:.1f}%" for season, value in cov["by_season"].items())
            st.write(f"**{h} held-out coverage:** {cov['overall_cov']:.1f}% overall; {by_season}.")
    except (OSError, ValueError, KeyError):
        st.warning("Saved interval coverage metrics could not be loaded.")
    st.subheader("Limitations")
    st.markdown("- CAMS Global is a broad model grid, not a monitor at Darussalam; local spikes and spatial differences can be missed.\n- Mendeley and Open-Meteo expose valid-time PM estimates but not per-row CAMS initialization/lead metadata. The alignment uses only values with valid timestamps at or before the issue time, but the historical API does not provide archived run vintages for a strict as-issued replay.\n- CAMS forecast errors vary by year; see the annual source error table in `reports/live_source_decision.md`.\n- Winter and post-monsoon interval coverage is lower than overall coverage. Sudden pollution spikes above 400 µg/m³ are often underpredicted.\n- The training target record has a Feb–Jun 2021 measurement gap and comes from one station.\n- Weather and live PM₂.₅ inputs are modeled; do not interpret the output as an official observation or health advisory.")
    st.subheader("Terms and updates")
    st.markdown("Open-Meteo's free API is **non-commercial use only**; see [Open-Meteo terms](https://open-meteo.com/en/terms). CAMS model data attribution is required. AirNow archive data is provided by the US EPA / U.S. Department of State, but is not a live source.\n\nThe timestamp currently selected is **" + context["now"].strftime("%Y-%m-%d %H:%M") + " Asia/Dhaka**. When demo data is shown, this is the historical sample time, not the current time.")


def render_page(page: str, context: dict) -> None:
    if page == "Forecast":
        _render_forecast(context)
    elif page == "History Explorer":
        _render_history()
    elif page == "Model Performance":
        _render_performance()
    else:
        _render_about(context)
