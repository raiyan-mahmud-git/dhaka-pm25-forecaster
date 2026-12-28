"""Streamlit Community Cloud entry point for the Dhaka forecast dashboard."""

import streamlit as st

from app.pages import get_forecast_context, render_page


def main() -> None:
    st.set_page_config(
        page_title="Dhaka PM₂.₅ Forecast",
        page_icon="🌫️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    with st.sidebar:
        st.markdown("## Dhaka Air\n#### Daily PM₂.₅ outlook")
        dark_mode = st.toggle("Dark mode", key="dark_mode", help="Switch the dashboard between light and dark colors.")
        page = st.radio(
            "Navigate",
            ["Forecast", "History Explorer", "Model Performance", "About / Data"],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Live outlooks use weather and calendar inputs only. Optional CAMS PM₂.₅ is a modeled estimate, not a local monitor reading. “Preview with simulated data” shows made-up values for layout previews only.")
        st.session_state["offline_demo"] = st.toggle(
            "Preview with simulated data",
            value=False,
            help="Generated values for UI preview only; they are not historical or live measurements.",
        )

    palette = {
        "bg": "#101820" if dark_mode else "#F5F7F8",
        "surface": "#1B2731" if dark_mode else "#FFFFFF",
        "surface_alt": "#24333F" if dark_mode else "#EEF3F5",
        "text": "#E8F0F3" if dark_mode else "#172B35",
        "muted": "#A8BBC3" if dark_mode else "#617780",
        "border": "#344651" if dark_mode else "#DCE5E8",
        "accent": "#67D5E6" if dark_mode else "#0E7490",
        "sidebar": "#0B2029" if dark_mode else "#102F3B",
        "shadow": "#00000055" if dark_mode else "#102F3B12",
    }
    category_colors = {
        "00e400": ("#116329", "#69DB88"),
        "ffff00": ("#705900", "#F4DB58"),
        "ff7e00": ("#954500", "#FFAD66"),
        "ff0000": ("#B91C1C", "#FF7777"),
        "8f3f97": ("#793489", "#E4A0EC"),
        "7e0023": ("#820029", "#FF91AF"),
    }
    category_styles = " ".join(
        f"--category-{name}: {colors[int(dark_mode)]};" for name, colors in category_colors.items()
    )
    css = """
    <style>
      :root {
        --app-bg: __BG__; --app-surface: __SURFACE__; --app-surface-alt: __SURFACE_ALT__;
        --app-text: __TEXT__; --app-muted: __MUTED__; --app-border: __BORDER__;
        --app-accent: __ACCENT__; --app-sidebar: __SIDEBAR__; --app-shadow: __SHADOW__;
        __CATEGORIES__
      }
      .stApp, [data-testid="stAppViewContainer"] { background: var(--app-bg); color: var(--app-text); }
      [data-testid="stHeader"] { background: transparent; }
      .block-container {
        width: 100%; max-width: none; box-sizing: border-box;
        padding: 2rem clamp(1.5rem, 2.5vw, 2.75rem) 3rem;
      }
      [data-testid="stSidebar"] { background: var(--app-sidebar); }
      [data-testid="stSidebar"] * { color: #F3F8FA; }
      [data-testid="stMain"] h1, [data-testid="stMain"] h2,
      [data-testid="stMain"] h3, [data-testid="stMain"] p,
      [data-testid="stMain"] label { color: var(--app-text); }
      [data-testid="stMain"] [data-testid="stCaptionContainer"],
      [data-testid="stMain"] [data-testid="stCaptionContainer"] * { color: var(--app-muted); }
      [data-testid="stMain"] [data-testid="stExpander"] details > summary {
        color: var(--app-text) !important; background-color: var(--app-surface) !important;
      }
      [data-testid="stMain"] [data-testid="stExpander"] details > summary * {
        color: var(--app-text) !important; fill: currentColor;
      }
      [data-testid="stMain"] [data-testid="stExpander"] details > summary:hover,
      [data-testid="stMain"] [data-testid="stExpander"] details > summary:focus,
      [data-testid="stMain"] [data-testid="stExpander"] details > summary:focus-visible {
        color: var(--app-text) !important; background-color: var(--app-surface-alt) !important;
      }
      [data-testid="stMain"] button[data-testid^="stBaseButton-"],
      [data-testid="stMain"] button[kind="secondary"],
      [data-testid="stMain"] button[kind="primary"] {
        background: var(--app-surface) !important; color: var(--app-text) !important;
        border: 1px solid var(--app-border) !important; opacity: 1 !important;
      }
      [data-testid="stMain"] button[data-testid^="stBaseButton-"] *,
      [data-testid="stMain"] button[kind="secondary"] *,
      [data-testid="stMain"] button[kind="primary"] * { color: var(--app-text) !important; }
      [data-testid="stMain"] button[data-testid^="stBaseButton-"]:hover,
      [data-testid="stMain"] button[kind="secondary"]:hover,
      [data-testid="stMain"] button[kind="primary"]:hover {
        background: var(--app-surface-alt) !important; border-color: var(--app-accent) !important;
      }
      [data-testid="stMain"] button[data-testid^="stBaseButton-"]:disabled,
      [data-testid="stMain"] button[kind="secondary"]:disabled,
      [data-testid="stMain"] button[kind="primary"]:disabled { opacity: 1 !important; }
      a { color: var(--app-accent); }
      .st-key-current_estimate { margin: .75rem 0 1.25rem; }
      .st-key-forecast_24h, .st-key-forecast_48h {
        box-sizing: border-box; height: 100%; padding: 1.1rem 1.25rem;
        background: var(--app-surface); border: 1px solid var(--app-border);
        border-top: 4px solid var(--app-accent); border-radius: 16px;
        box-shadow: 0 5px 20px var(--app-shadow);
      }
      .st-key-forecast_48h { border-top-color: var(--app-muted); }
      .st-key-forecast_24h [data-testid="stMetricValue"],
      .st-key-forecast_48h [data-testid="stMetricValue"] {
        font-size: clamp(2rem, 3vw, 3rem); font-weight: 700; line-height: 1.15;
      }
      .outlook-range {
        position: relative; height: .6rem; margin: .45rem .4rem .7rem;
        border-radius: 1rem; background: var(--app-border);
      }
      .outlook-range-interval {
        position: absolute; height: 100%; border-radius: 1rem; background: var(--app-accent);
      }
      .outlook-range-point, .outlook-range-seasonal {
        position: absolute; top: 50%; transform: translate(-50%, -50%);
      }
      .outlook-range-point {
        width: .95rem; height: .95rem; border: 2px solid var(--app-text);
        border-radius: 50%; background: var(--app-surface); z-index: 1;
      }
      .outlook-range-seasonal {
        width: 3px; height: 1.35rem; background: var(--app-text);
      }
      .st-key-confidence_24h, .st-key-confidence_48h {
        min-height: 88px; display: flex; align-items: center; margin: .15rem 0 .8rem;
      }
      .st-key-confidence_24h [data-testid="stAlert"],
      .st-key-confidence_48h [data-testid="stAlert"] { width: 100%; margin: 0; }
      [data-testid="stHorizontalBlock"] { align-items: stretch !important; }
      [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { display: flex; flex-direction: column; }
      [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > div { flex: 1; }
      [data-testid="stHorizontalBlock"]:has(.st-key-forecast_24h):has(.st-key-forecast_48h) {
        align-items: stretch !important;
      }
      [data-testid="stColumn"]:has(.st-key-forecast_24h),
      [data-testid="stColumn"]:has(.st-key-forecast_48h) {
        display: flex; flex-direction: column; min-width: 0;
      }
      [data-testid="stColumn"]:has(.st-key-forecast_24h) > [data-testid="stVerticalBlock"],
      [data-testid="stColumn"]:has(.st-key-forecast_48h) > [data-testid="stVerticalBlock"] {
        flex: 1 1 auto;
      }
      div[data-testid="stMetric"] {
        background: var(--app-surface); color: var(--app-text);
        border: 1px solid var(--app-border); border-radius: 12px; padding: .8rem;
      }
      .st-key-forecast_24h [data-testid="stMetric"],
      .st-key-forecast_48h [data-testid="stMetric"] {
        background: transparent; border: 0; border-radius: 0; padding: 0;
      }
      [data-testid="stMetricLabel"], [data-testid="stMetricValue"], [data-testid="stMetricDelta"] { color: var(--app-text); }
      div[data-testid="stAlert"] { background: var(--app-surface-alt); border: 1px solid var(--app-border); color: var(--app-text) !important; }
      div[data-testid="stAlert"] * { color: var(--app-text) !important; }
      [data-testid="stDataFrame"], [data-testid="stTable"] { background: var(--app-surface); }
      [data-testid="stTable"] th, [data-testid="stTable"] td {
        color: var(--app-text); background: var(--app-surface); border-color: var(--app-border);
      }
      [data-testid="stTable"] th { background: var(--app-surface-alt); }
      [data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: .85rem; }
      [data-baseweb="input"] > div, [data-baseweb="select"] > div,
      [data-baseweb="textarea"] > div, input, textarea {
        background: var(--app-surface); color: var(--app-text); border-color: var(--app-border);
      }
      @media (max-width: 760px) {
        .block-container { padding: 1.25rem 1rem 2rem; }
        [data-testid="stHorizontalBlock"]:has(.st-key-forecast_24h):has(.st-key-forecast_48h) {
          flex-direction: column;
        }
        [data-testid="stColumn"]:has(.st-key-forecast_24h),
        [data-testid="stColumn"]:has(.st-key-forecast_48h) {
          width: 100% !important; flex: 1 1 auto !important;
        }
        .st-key-forecast_24h, .st-key-forecast_48h { height: auto; }
        .st-key-confidence_24h, .st-key-confidence_48h { min-height: 0; }
      }
    </style>
    """
    css = css.replace("__CATEGORIES__", category_styles)
    for token, key in (
        ("__BG__", "bg"), ("__SURFACE__", "surface"), ("__SURFACE_ALT__", "surface_alt"),
        ("__TEXT__", "text"), ("__MUTED__", "muted"), ("__BORDER__", "border"),
        ("__ACCENT__", "accent"), ("__SIDEBAR__", "sidebar"), ("__SHADOW__", "shadow"),
    ):
        css = css.replace(token, palette[key])
    st.markdown(css, unsafe_allow_html=True)

    with st.spinner("Checking the latest inputs…"):
        context = get_forecast_context(include_current_cams=page == "About / Data")
    render_page(page, context)


if __name__ == "__main__":
    main()
