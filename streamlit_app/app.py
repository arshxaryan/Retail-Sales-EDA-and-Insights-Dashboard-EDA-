"""
Streamlit dashboard for the Retail Sales EDA project.

Run with:
    streamlit run streamlit_app/app.py

The dashboard reads data/raw/*.csv by default (or the RETAIL_CSV env var),
cleans it through the same pipeline used by the notebook, and shows KPI cards,
interactive Plotly charts, a filtered data table and a CSV download.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Make src/ importable when Streamlit is launched from the project root.
BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retail_pipeline import (  # noqa: E402
    build_summary,
    clean_data,
    customer_summary,
    group_summary,
    load_and_inspect,
    monthly_trend,
    product_treemap_summary,
    seasonality,
)

st.set_page_config(
    page_title="Retail Sales EDA Dashboard",
    page_icon=":bar_chart:",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"], .stMarkdown, .stText, p, label, span, div {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: radial-gradient(circle at top, #16263d 0%, #0f172a 45%, #0b1220 100%);
        color: #E5EEF7;
    }
    .block-container { padding-top: 4.5rem; padding-bottom: 2rem; max-width: 1500px; }

    /* ---------- HERO ---------- */
    .hero {
        background: linear-gradient(120deg, #0f2f52 0%, #1d4e89 45%, #0f9f9a 100%);
        color: #ffffff;
        padding: 1.8rem 2rem;
        border-radius: 22px;
        margin-bottom: 1.2rem;
        box-shadow: 0 18px 40px rgba(0, 0, 0, 0.28);
        border: 1px solid rgba(255,255,255,0.08);
    }
    .hero h1 { margin: 0; font-size: 2.05rem; font-weight: 800; color: #ffffff !important; letter-spacing: -0.02em; }
    .hero p { margin: .55rem 0 0 0; opacity: .96; font-size: 1rem; color: #dbeafe !important; max-width: 900px; }
    .hero-badge {
        display: inline-block; background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.18);
        color: #fff; padding: 0.28rem 0.7rem; border-radius: 999px; font-size: 0.78rem; font-weight: 600; margin-bottom: 0.8rem;
    }

    /* ---------- SIDEBAR (DARK BLUE THEME, HIGH VISIBILITY) ---------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #102a43 0%, #163a5f 100%) !important;
        border-right: 1px solid #274c6d;
        box-shadow: 2px 0 18px rgba(0, 0, 0, 0.2);
    }
    section[data-testid="stSidebar"] > div { background: transparent !important; }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; padding-left: 1rem; padding-right: 1rem; }
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div, section[data-testid="stSidebar"] small,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label,
    section[data-testid="stSidebar"] [data-testid="stMetricLabel"],
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a,
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] span {
        color: #F1F5F9 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *,
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] [data-testid="stMetricLabel"] p { color: #CBD5E1 !important; }
    section[data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #5eead4 !important; font-weight: 700 !important; }
    section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.18) !important; }
    /* Inputs stay white for readability, text dark */
    section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] textarea {
        color: #1E293B !important; -webkit-text-fill-color: #1E293B !important; background: #ffffff !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] > div,
    section[data-testid="stSidebar"] [data-baseweb="input"] > div,
    section[data-testid="stSidebar"] [data-baseweb="base-input"] > div {
        background: #ffffff !important; border: 1px solid #c7d7ea !important; border-radius: 12px !important;
        color: #1E293B !important; box-shadow: 0 1px 2px rgba(0,0,0,0.12);
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] *, section[data-testid="stSidebar"] [data-baseweb="select"] span { color: #1E293B !important; -webkit-text-fill-color: #1E293B !important; }
    section[data-testid="stSidebar"] [data-baseweb="tag"] { background: #dbeafe !important; color: #1E293B !important; border-radius: 8px !important; }
    section[data-testid="stSidebar"] [data-baseweb="tag"] span { color: #1E293B !important; -webkit-text-fill-color: #1E293B !important; }
    section[data-testid="stSidebar"] svg { fill: #E2E8F0 !important; color: #E2E8F0 !important; }
    section[data-testid="stSidebar"] [data-baseweb="select"] svg,
    section[data-testid="stSidebar"] [data-baseweb="input"] svg,
    section[data-testid="stSidebar"] [data-baseweb="base-input"] svg { fill: #475569 !important; color: #475569 !important; }

    /* ---------- SIDEBAR MULTISELECT (Region / Category / Segment) ---------- */
    section[data-testid="stSidebar"] [data-testid="stMultiSelect"] [role="group"] {
        background: #13243a !important;
        border: 1px solid #35506f !important;
        border-radius: 12px !important;
        padding: 5px 7px !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.02);
        transition: border-color .15s ease, box-shadow .15s ease;
    }
    section[data-testid="stSidebar"] [data-testid="stMultiSelect"] [role="group"]:focus-within {
        border-color: #60a5fa !important;
        box-shadow: 0 0 0 3px rgba(96,165,250,0.18);
    }
    section[data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-testid="stMultiSelectTagsContainer"] {
        background: transparent !important;
        padding: 0 !important;
        display: flex !important;
        flex-wrap: wrap !important;
        align-items: center !important;
        gap: 6px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMultiSelect"] input {
        background: transparent !important;
        color: #F1F5F9 !important;
        -webkit-text-fill-color: #F1F5F9 !important;
        border: 0 !important;
        box-shadow: none !important;
        min-width: 44px !important;
        flex: 1 1 44px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMultiSelect"] input::placeholder {
        color: #8FA6BF !important;
        -webkit-text-fill-color: #8FA6BF !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-tag] {
        background: rgba(96,165,250,0.16) !important;
        border: 1px solid #3a6f9e !important;
        border-radius: 8px !important;
        color: #E5EEF7 !important;
        padding: 3px 6px !important;
        margin: 0 !important;
        height: 26px !important;
        display: inline-flex !important;
        align-items: center !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-tag] span {
        color: #E5EEF7 !important;
        -webkit-text-fill-color: #E5EEF7 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        line-height: 1 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-tag] button {
        color: #C8D8EA !important;
        background: transparent !important;
        border: 0 !important;
        margin-left: 3px !important;
        padding: 0 !important;
        display: inline-flex !important;
        align-items: center !important;
        cursor: pointer;
    }
    section[data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-tag] button:hover {
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-tag] svg {
        fill: currentColor !important;
        color: currentColor !important;
        width: 8px !important;
        height: 8px !important;
    }
    /* Multiselect dropdown is portaled to <body>, so style it globally */
    [data-testid="stMultiSelectDropdown"] {
        background: #13243a !important;
        border: 1px solid #35506f !important;
        border-radius: 12px !important;
        box-shadow: 0 16px 34px rgba(0,0,0,0.45) !important;
    }
    [data-testid="stMultiSelectDropdown"] [role="option"],
    [data-testid="stMultiSelectDropdown"] [role="option"] * {
        background: transparent !important;
        color: #E5EEF7 !important;
        -webkit-text-fill-color: #E5EEF7 !important;
    }
    [data-testid="stMultiSelectDropdown"] [role="option"]:hover,
    [data-testid="stMultiSelectDropdown"] [role="option"][aria-selected="true"] {
        background: #1d3550 !important;
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover { background: rgba(255,255,255,0.08) !important; }

    /* Dropdown/menu popover readability */
    div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] {
        background: #ffffff !important; color: #1E293B !important; border: 1px solid #dbe5f0 !important;
    }
    li[role="option"], li[role="option"] * { color: #1E293B !important; background: #ffffff !important; -webkit-text-fill-color: #1E293B !important; }
    li[role="option"]:hover, li[role="option"][aria-selected="true"] { background: #eff6ff !important; color: #0f172a !important; }

    /* ---------- KPI CARDS ---------- */
    .kpi-card {
        background: linear-gradient(180deg, #1a2740 0%, #152238 100%);
        border: 1px solid #2a3f5f;
        border-radius: 18px;
        padding: 1rem 1.1rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.22);
        min-height: 128px;
        position: relative; overflow: hidden;
        transition: transform .18s ease, box-shadow .18s ease;
    }
    .kpi-card:hover { transform: translateY(-2px); box-shadow: 0 14px 32px rgba(0, 0, 0, 0.3); }
    .kpi-top { display: flex; align-items: center; justify-content: space-between; gap: .75rem; }
    .kpi-label { color: #B6C7DA; font-size: .86rem; font-weight: 600; margin-bottom: .45rem; }
    .kpi-value { color: #F8FAFC; font-size: 1.85rem; font-weight: 800; line-height: 1.15; letter-spacing: -0.02em; }
    .kpi-icon { width: 42px; height: 42px; border-radius: 12px; display: flex; align-items: center; justify-content: center; font-size: 1.15rem; font-weight: 700; }
    .kpi-note { margin-top: .55rem; color: #94A9C0; font-size: .78rem; }
    .kpi-blue .kpi-icon { background: rgba(59,130,246,0.18); color: #60a5fa; }
    .kpi-green .kpi-icon { background: rgba(16,185,129,0.18); color: #34d399; }
    .kpi-teal .kpi-icon { background: rgba(20,184,166,0.18); color: #2dd4bf; }
    .kpi-amber .kpi-icon { background: rgba(245,158,11,0.18); color: #fbbf24; }
    .kpi-violet .kpi-icon { background: rgba(139,92,246,0.18); color: #a78bfa; }
    .kpi-accent { position: absolute; right: -20px; top: -20px; width: 90px; height: 90px; border-radius: 50%; opacity: .18; }
    .kpi-blue .kpi-accent { background: #60a5fa; }
    .kpi-green .kpi-accent { background: #34d399; }
    .kpi-teal .kpi-accent { background: #2dd4bf; }
    .kpi-amber .kpi-accent { background: #fbbf24; }
    .kpi-violet .kpi-accent { background: #a78bfa; }

    /* ---------- CHARTS / CONTAINERS ---------- */
    [data-testid="stPlotlyChart"] {
        background: #152238;
        border: 1px solid #2a3f5f;
        border-radius: 18px;
        padding: 0.6rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.2);
        overflow: hidden;
    }
    [data-testid="stPlotlyChart"]:hover { box-shadow: 0 14px 32px rgba(0, 0, 0, 0.28); }
    [data-testid="stDataFrame"] {
        border-radius: 14px; overflow: hidden; border: 1px solid #2a3f5f;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.18); background: #152238;
    }

    /* ---------- TYPOGRAPHY / SECTIONS ---------- */
    h1, h2, h3, h4 { color: #F1F5F9 !important; letter-spacing: -0.02em; font-weight: 800 !important; }
    p, li, label, span, div { color: #E5EEF7; }
    .section-sub { color: #B6C7DA !important; margin-top: -0.4rem; margin-bottom: 0.8rem; font-size: 0.95rem; }
    .stCaption, [data-testid="stCaptionContainer"] * { color: #B6C7DA !important; }
    .stMarkdown, [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { color: #E5EEF7 !important; }

    /* ---------- BUTTONS ---------- */
    .stDownloadButton button, .stButton button {
        border-radius: 12px !important; border: 1px solid #3a5a7f !important; font-weight: 600 !important;
        background: #1a2f4a !important; color: #F1F5F9 !important; min-height: 44px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.18);
    }
    .stDownloadButton button:hover, .stButton button:hover { border-color: #60a5fa !important; color: #ffffff !important; background: #23405f !important; }

    /* ---------- INPUTS / WIDGETS (MAIN) ---------- */
    .stTextInput input, .stNumberInput input, .stDateInput input, .stTextArea textarea {
        background: #13243a !important; color: #F1F5F9 !important; -webkit-text-fill-color: #F1F5F9 !important;
        border: 1px solid #35506f !important; border-radius: 10px !important;
    }
    [data-baseweb="select"] > div { background: #13243a !important; border-color: #35506f !important; }
    [data-baseweb="select"] * { color: #F1F5F9 !important; -webkit-text-fill-color: #F1F5F9 !important; }
    [data-baseweb="tag"] { background: #244766 !important; }
    [data-baseweb="tag"] span { color: #F1F5F9 !important; }

    /* ---------- EXPANDER / ALERTS ---------- */
    details { background: #152238; border: 1px solid #2a3f5f; border-radius: 14px; padding: 0.2rem 0.5rem; }
    details summary, details summary * { color: #F1F5F9 !important; }
    [data-testid="stAlert"] { border-radius: 12px; }

    /* ---------- RESPONSIVE ---------- */
    @media (max-width: 1100px) { .kpi-value { font-size: 1.55rem; } }
    @media (max-width: 900px) {
        .hero { padding: 1.3rem 1.1rem; border-radius: 16px; }
        .hero h1 { font-size: 1.65rem; }
        .block-container { padding-left: 0.8rem; padding-right: 0.8rem; }
        [data-testid="stHorizontalBlock"] { gap: 0.75rem; }
    }
    @media (max-width: 640px) {
        .hero h1 { font-size: 1.4rem; }
        .hero p { font-size: 0.92rem; }
        .kpi-card { min-height: 110px; }
        .kpi-value { font-size: 1.45rem; }
    }
    .main .block-container { overflow-x: hidden; }
    [data-testid="stPlotlyChart"] > div { width: 100% !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Loading and cleaning data...")
def get_data() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load raw data, clean it, and cache the result for the session."""
    raw, source_path = load_and_inspect()
    clean, _ = clean_data(raw)
    return raw, clean, str(source_path)


def filter_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply sidebar filters and return the filtered DataFrame."""
    st.sidebar.markdown("### Filters")
    st.sidebar.caption(
        "Refine the dashboard by date, region, category, and segment. "
        "All KPIs and charts update instantly."
    )

    # Date range
    min_date = df["Order Date"].min().date()
    max_date = df["Order Date"].max().date()
    date_range = st.sidebar.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
    else:
        start, end = min_date, max_date

    # Region / Category / Segment
    regions = sorted(df["Region"].dropna().unique().tolist())
    categories = sorted(df["Category"].dropna().unique().tolist())
    segments = sorted(df["Segment"].dropna().unique().tolist())

    selected_regions = st.sidebar.multiselect("Region", regions, default=regions)
    selected_categories = st.sidebar.multiselect("Category", categories, default=categories)
    selected_segments = st.sidebar.multiselect("Segment", segments, default=segments)

    filtered = df[
        (df["Order Date"].dt.date >= start)
        & (df["Order Date"].dt.date <= end)
        & (df["Region"].isin(selected_regions))
        & (df["Category"].isin(selected_categories))
        & (df["Segment"].isin(selected_segments))
    ].copy()

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Upload & Analyze")
    st.sidebar.caption("Need EDA for a different file? Open **Upload and Analyze** from the page menu above.")
    st.sidebar.markdown("---")
    st.sidebar.metric("Rows after filters", f"{len(filtered):,}")
    st.sidebar.caption(f"Source: `{Path(get_data()[2]).name}`")
    return filtered


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------


def chart_title(fig, title: str, insight: str, x: str = "", y: str = "") -> None:
    """Apply consistent title and axis styling; store the insight for below the chart."""
    layout: dict = {
        "title": {"text": f"<b>{title}</b>", "font": {"size": 14, "color": "#F1F5F9", "family": "Inter"}},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "#13243a",
        "font": {"family": "Inter", "color": "#D7E5F3"},
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1, "font": {"color": "#D7E5F3", "size": 10}, "title": {"text": ""}},
        "hoverlabel": {"bgcolor": "#1a2f4a", "font_size": 12, "font_family": "Inter", "font_color": "#F1F5F9"},
        "colorway": ["#60a5fa", "#2dd4bf", "#fbbf24", "#a78bfa", "#f87171", "#34d399"],
        "meta": {"insight": insight},
        "margin": dict(l=45, r=30, t=105, b=70),
    }
    if x:
        layout["xaxis_title"] = x
        layout["xaxis"] = {
            **(fig.layout.xaxis.to_plotly_json() if fig.layout.xaxis else {}),
            "title_standoff": 14,
            "automargin": True,
            "gridcolor": "#2a3f5f",
            "linecolor": "#3a5270",
            "zerolinecolor": "#3a5270",
            "tickfont": {"color": "#C8D8EA"},
            "title": {"font": {"color": "#D7E5F3"}},
        }
    if y:
        layout["yaxis_title"] = y
        layout["yaxis"] = {
            **(fig.layout.yaxis.to_plotly_json() if fig.layout.yaxis else {}),
            "automargin": True,
            "gridcolor": "#2a3f5f",
            "linecolor": "#3a5270",
            "zerolinecolor": "#3a5270",
            "tickfont": {"color": "#C8D8EA"},
            "title": {"font": {"color": "#D7E5F3"}},
        }
    fig.update_layout(**layout)


def show_chart(fig) -> None:
    """Render a Plotly chart and place its insight in normal flow below the chart.

    Keeping the caption outside the SVG prevents it from colliding with the
    x-axis title when the dashboard is viewed on narrow laptop/mobile widths.
    """
    st.plotly_chart(fig, width="stretch")
    insight = None
    try:
        meta = fig.layout.meta
        if isinstance(meta, dict):
            insight = meta.get("insight")
    except Exception:
        pass
    if insight:
        st.caption(f"Insight: {insight}")


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------


def main() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-badge">Business Analytics Dashboard</div>
          <h1>Retail Sales EDA and Insights Dashboard</h1>
          <p>Track performance, uncover profit drivers, and explore trends with interactive filters. Open <b>Upload & Analyze</b> to run instant EDA on any CSV.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        raw, clean, source_path = get_data()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info(
            "Add your CSV to `data/raw/` (or set `RETAIL_CSV`) and refresh. "
            "The project expects columns like Order ID, Order Date, Customer, "
            "Segment, Region, Category, Product, Sales, Quantity, Discount, Profit."
        )
        st.stop()
    except Exception as exc:
        st.error(f"Could not load data: {exc}")
        st.stop()

    filtered = filter_data(clean)

    if filtered.empty:
        st.warning("No rows match the current filters. Widen the filters to see charts.")
        st.stop()

    # ---- KPI cards ----
    summary = build_summary(filtered)
    st.subheader("Key Performance Indicators")
    st.markdown("<p class='section-sub'>A quick view of business performance for the selected filters.</p>", unsafe_allow_html=True)

    kpis = [
        ("Total Sales", f"{summary['Total Sales']:,.2f}", "$", "Revenue from filtered orders", "kpi-blue"),
        ("Total Profit", f"{summary['Total Profit']:,.2f}", "P", "Profit after costs", "kpi-green"),
        ("Profit Margin", f"{summary['Profit Margin %']:.2f}%", "%", "Profit as share of sales", "kpi-teal"),
        ("Orders", f"{summary['Number of Orders']:,}", "#", "Unique orders in view", "kpi-amber"),
        ("Avg Order Value", f"{summary['Average Order Value']:,.2f}", "A", "Average sales per order", "kpi-violet"),
    ]
    cols = st.columns(5)
    for col, (label, value, icon, note, tone) in zip(cols, kpis):
        col.markdown(
            f"""
            <div class="kpi-card {tone}">
              <div class="kpi-accent"></div>
              <div class="kpi-top">
                <div>
                  <div class="kpi-label">{label}</div>
                  <div class="kpi-value">{value}</div>
                </div>
                <div class="kpi-icon">{icon}</div>
              </div>
              <div class="kpi-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"<p class='section-sub' style='margin-top:0.85rem;'>Showing <b>{len(filtered):,}</b> order lines from <b>{summary['Number of Orders']:,}</b> orders (<b>{summary['Unique Customers']:,}</b> customers). Raw rows: {len(raw):,}; clean rows: {len(clean):,}.</p>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # ---- Row 1: trend + category ----
    st.subheader("Sales and Profit Trends")
    c1, c2 = st.columns(2)

    with c1:
        trend = monthly_trend(filtered)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=trend["Order Month"], y=trend["Total Sales"],
            mode="lines+markers", name="Total Sales", line=dict(color="#60a5fa", width=3),
            marker=dict(size=7),
        ))
        fig.add_trace(go.Scatter(
            x=trend["Order Month"], y=trend["Total Profit"],
            mode="lines+markers", name="Total Profit", line=dict(color="#2dd4bf", width=3),
            marker=dict(size=7),
            yaxis="y2",
        ))
        peak = trend.loc[trend["Total Sales"].idxmax(), "Order Month"]
        fig.update_layout(
            title={"text": "<b>Monthly Sales and Profit Trend</b>", "font": {"size": 14, "color": "#F1F5F9", "family": "Inter"}},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#13243a",
            font={"family": "Inter", "color": "#D7E5F3"},
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1, "font": {"color": "#D7E5F3", "size": 10}, "title": {"text": ""}},
            hoverlabel={"bgcolor": "#1a2f4a", "font_size": 12, "font_family": "Inter", "font_color": "#F1F5F9"},
            xaxis=dict(title="Order Month", title_standoff=14, automargin=True, gridcolor="#2a3f5f", linecolor="#3a5270", tickfont={"color": "#C8D8EA"}, title_font={"color": "#D7E5F3"}),
            yaxis=dict(title="Total Sales", automargin=True, gridcolor="#2a3f5f", linecolor="#3a5270", tickfont={"color": "#C8D8EA"}, title_font={"color": "#D7E5F3"}),
            yaxis2=dict(title="Total Profit", overlaying="y", side="right", automargin=True, gridcolor="#2a3f5f", tickfont={"color": "#C8D8EA"}, title_font={"color": "#D7E5F3"}),
            margin=dict(l=55, r=55, t=105, b=70),
            meta={"insight": f"{peak} is the strongest sales month in the filtered view."},
        )
        show_chart(fig)

    with c2:
        category = group_summary(filtered, "Category")
        fig = px.bar(
            category, x="Category", y=["Total Sales", "Total Profit"],
            barmode="group", title="Sales and Profit by Category",
        )
        top_cat = category.iloc[0]["Category"] if not category.empty else "n/a"
        chart_title(
            fig, "Sales and Profit by Category",
            f"{top_cat} leads sales in the current filter.",
            "Category", "Amount",
        )
        show_chart(fig)

    # ---- Row 2: region + segment ----
    c3, c4 = st.columns(2)
    with c3:
        region = group_summary(filtered, "Region", sort_by="Total Profit")
        fig = px.bar(
            region, x="Region", y="Total Profit", color="Total Profit",
            color_continuous_scale="Tealgrn", title="Profit by Region",
        )
        best_region = region.iloc[0]["Region"] if not region.empty else "n/a"
        chart_title(fig, "Profit by Region",
                    f"{best_region} is the most profitable region in this view.",
                    "Region", "Total Profit")
        show_chart(fig)

    with c4:
        segment = group_summary(filtered, "Segment")
        fig = px.pie(segment, names="Segment", values="Total Sales", hole=0.45,
                     title="Sales Share by Segment")
        top_seg = segment.iloc[0]["Segment"] if not segment.empty else "n/a"
        chart_title(fig, "Sales Share by Segment",
                    f"{top_seg} contributes the largest share of filtered sales.",
                    "Segment", "Share of sales")
        show_chart(fig)

    # ---- Row 3: discount + scatter ----
    st.subheader("Discounts and Profitability")
    c5, c6 = st.columns(2)
    with c5:
        fig = px.box(filtered, x="Category", y="Discount", color="Category",
                     title="Discount Distribution by Category")
        chart_title(fig, "Discount Distribution by Category",
                    "Wider boxes mean more discount variation; watch categories with high medians.",
                    "Category", "Discount (0-1)")
        # x-axis already labels the categories, so the colour legend is redundant
        fig.update_layout(showlegend=False)
        show_chart(fig)

    with c6:
        fig = px.scatter(
            filtered, x="Discount", y="Profit", color="Category",
            hover_data=["Product", "Region", "Segment", "Sales"],
            title="Discount vs Profit",
        )
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        chart_title(fig, "Discount vs Profit",
                    "Points below zero show loss-making orders; they often appear at higher discounts.",
                    "Discount (0-1)", "Profit")
        show_chart(fig)

    # ---- Row 4: top/bottom products + seasonality ----
    st.subheader("Products and Seasonality")
    c7, c8 = st.columns(2)
    with c7:
        top_products = group_summary(filtered, "Product", top_n=10)
        fig = px.bar(top_products, y="Product", x="Total Sales", orientation="h",
                     color="Total Profit", color_continuous_scale="RdYlGn",
                     title="Top 10 Products by Sales")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        leader = top_products.iloc[0]["Product"] if not top_products.empty else "n/a"
        chart_title(fig, "Top 10 Products by Sales",
                    f"{leader} is the top-selling product in the current view.",
                    "Total Sales", "Product")
        show_chart(fig)

    with c8:
        season = seasonality(filtered)
        fig = px.line(season, x="Month Name", y="Average Sales", markers=True,
                      title="Seasonality: Average Sales by Month")
        peak_season = season.loc[season["Average Sales"].idxmax(), "Month Name"] if not season.empty else "n/a"
        chart_title(fig, "Seasonality: Average Sales by Month",
                    f"{peak_season} has the highest average sales per order line.",
                    "Month", "Average Sales per Order Line")
        show_chart(fig)

    # ---- Row 5: treemap + customer type ----
    c9, c10 = st.columns(2)
    with c9:
        treemap_df = product_treemap_summary(filtered, top_n=15)
        if not treemap_df.empty:
            fig = px.treemap(
                treemap_df, path=["Category", "Product"], values="Total Sales",
                color="Total Profit", color_continuous_scale="RdYlGn",
                title="Product Treemap (Top 15 by Sales)",
            )
            chart_title(fig, "Product Treemap (Top 15 by Sales)",
                        "Larger rectangles sell more; redder colors indicate weaker profit.",
                        "Category / Product", "Total Sales")
            show_chart(fig)

    with c10:
        customers, customer_types = customer_summary(filtered)
        fig = px.pie(customer_types, names="Customer Type", values="Customers",
                     hole=0.45, title="Repeat vs One-Time Customers")
        repeat_count = int(
            customer_types.loc[customer_types["Customer Type"] == "Repeat", "Customers"].sum()
        ) if not customer_types.empty else 0
        chart_title(fig, "Repeat vs One-Time Customers",
                    f"{repeat_count:,} customers placed more than one order.",
                    "Customer type", "Share of customers")
        show_chart(fig)

    # ---- Data table and download ----
    st.subheader("Filtered data")
    st.dataframe(filtered, width="stretch", height=320)

    csv_buffer = io.StringIO()
    export = filtered.copy()
    for col in ["Month Name", "Day Order", "Discount Band"]:
        if col in export.columns:
            export[col] = export[col].astype(str)
    export.to_csv(csv_buffer, index=False)
    st.download_button(
        label="Download filtered CSV",
        data=csv_buffer.getvalue().encode("utf-8"),
        file_name="retail_sales_filtered.csv",
        mime="text/csv",
    )

    with st.expander("How to read this dashboard"):
        st.markdown(
            """
            - **Sales** is revenue from order lines. **Profit** is what remains after costs.
            - **Profit Margin** = Profit / Sales × 100. A high-sales category can still have a weak margin.
            - **Discount** is shown as a 0-1 fraction (0.20 means 20%).
            - The charts are interactive: hover for details, zoom with the toolbar, and double-click to reset.
            - Filters change every KPI, chart and the downloadable CSV.
            """
        )


if __name__ == "__main__":
    main()
