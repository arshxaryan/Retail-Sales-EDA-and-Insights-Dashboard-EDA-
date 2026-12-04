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
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp {
        background: linear-gradient(180deg, #f7f9fc 0%, #eef3f8 100%);
    }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px; }
    /* Hero */
    .hero {
        background: linear-gradient(135deg, #1d3557 0%, #457b9d 60%, #2a9d8f 100%);
        color: white;
        padding: 1.6rem 1.8rem;
        border-radius: 18px;
        margin-bottom: 1rem;
        box-shadow: 0 10px 30px rgba(29,53,87,0.12);
    }
    .hero h1 { margin: 0; font-size: 2rem; font-weight: 700; color: white; }
    .hero p { margin: .45rem 0 0 0; opacity: .92; font-size: 0.98rem; }
    /* KPI cards */
    [data-testid="stMetric"] {
        min-height: 120px;
        background: #ffffff;
        padding: 1rem 1rem 0.8rem 1rem;
        border-radius: 16px;
        border: 1px solid #e8eef5;
        box-shadow: 0 4px 14px rgba(29,53,87,0.05);
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
    }
    [data-testid="stMetricLabel"] {
        min-height: 2.5rem;
        display: flex;
        align-items: flex-end;
        font-weight: 600;
        color: #5c6b7a;
    }
    [data-testid="stMetricValue"] {
        line-height: 1.2;
        color: #1d3557;
        font-weight: 700;
    }
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #fbfcfe;
        border-right: 1px solid #e9eef4;
    }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
    /* Headings */
    h2, h3 { color: #1d3557 !important; letter-spacing: -0.02em; }
    /* Plotly containers */
    [data-testid="stPlotlyChart"] {
        background: #ffffff;
        border: 1px solid #e8eef5;
        border-radius: 16px;
        padding: 0.5rem;
        box-shadow: 0 4px 14px rgba(29,53,87,0.04);
    }
    /* Buttons / download */
    .stDownloadButton button, .stButton button {
        border-radius: 10px;
        border: 1px solid #d7e3ef;
        font-weight: 600;
    }
    .stDownloadButton button:hover, .stButton button:hover {
        border-color: #457b9d;
        color: #1d3557;
    }
    /* Dataframe */
    [data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid #e8eef5;
    }
    /* Small info text */
    .small-note { color: #64748b; font-size: 0.9rem; }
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
    st.sidebar.header("Filters")
    st.sidebar.caption(
        "Filters apply to every KPI, chart and the download below. "
        "If a filter is empty, all values are included."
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
    st.sidebar.metric("Rows after filters", f"{len(filtered):,}")
    st.sidebar.caption(f"Source: `{Path(get_data()[2]).name}`")
    return filtered


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------


def chart_title(fig, title: str, insight: str, x: str = "", y: str = "") -> None:
    """Apply consistent title, axis labels and a one-line insight."""
    layout: dict = {
        "title": f"<b>{title}</b>",
        "annotations": [
            dict(
                x=0.5,
                y=-0.52,
                xref="paper",
                yref="paper",
                text=f"<i>Insight: {insight}</i>",
                showarrow=False,
                font=dict(size=12),
            )
        ],
        "margin": dict(l=60, r=30, t=70, b=215),
    }
    if x:
        layout["xaxis_title"] = x
        layout["xaxis"] = {**(fig.layout.xaxis.to_plotly_json() if fig.layout.xaxis else {}), "title_standoff": 32, "automargin": True}
    if y:
        layout["yaxis_title"] = y
        layout["yaxis"] = {**(fig.layout.yaxis.to_plotly_json() if fig.layout.yaxis else {}), "automargin": True}
    fig.update_layout(**layout)


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------


def main() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>Retail Sales EDA and Insights Dashboard</h1>
          <p>Explore sales, profit, customers, and trends with interactive filters. Use <b>Upload & Analyze</b> in the sidebar to analyze any CSV.</p>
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
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Sales", f"{summary['Total Sales']:,.2f}")
    k2.metric("Total Profit", f"{summary['Total Profit']:,.2f}")
    k3.metric("Profit Margin", f"{summary['Profit Margin %']:.2f}%")
    k4.metric("Orders", f"{summary['Number of Orders']:,}")
    k5.metric("Avg Order Value", f"{summary['Average Order Value']:,.2f}")

    st.caption(
        f"Showing {len(filtered):,} order lines from {summary['Number of Orders']:,} orders "
        f"({summary['Unique Customers']:,} customers). Raw rows: {len(raw):,}; "
        f"clean rows: {len(clean):,}."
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
            mode="lines+markers", name="Total Sales", line=dict(color="#1D3557"),
        ))
        fig.add_trace(go.Scatter(
            x=trend["Order Month"], y=trend["Total Profit"],
            mode="lines+markers", name="Total Profit", line=dict(color="#E76F51"),
            yaxis="y2",
        ))
        peak = trend.loc[trend["Total Sales"].idxmax(), "Order Month"]
        fig.update_layout(
            title="<b>Monthly Sales and Profit Trend</b>",
            xaxis=dict(title="Order Month", title_standoff=32, automargin=True),
            yaxis=dict(title="Total Sales", automargin=True),
            yaxis2=dict(title="Total Profit", overlaying="y", side="right", automargin=True),
            margin=dict(l=60, r=60, t=70, b=215),
            annotations=[dict(
                x=0.5,
                y=-0.52,
                xref="paper",
                yref="paper",
                text=f"<i>Insight: {peak} is the strongest sales month in the filtered view.</i>",
                showarrow=False,
                font=dict(size=12),
            )],
        )
        st.plotly_chart(fig, width="stretch")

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
        st.plotly_chart(fig, width="stretch")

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
        st.plotly_chart(fig, width="stretch")

    with c4:
        segment = group_summary(filtered, "Segment")
        fig = px.pie(segment, names="Segment", values="Total Sales", hole=0.45,
                     title="Sales Share by Segment")
        top_seg = segment.iloc[0]["Segment"] if not segment.empty else "n/a"
        chart_title(fig, "Sales Share by Segment",
                    f"{top_seg} contributes the largest share of filtered sales.",
                    "Segment", "Share of sales")
        st.plotly_chart(fig, width="stretch")

    # ---- Row 3: discount + scatter ----
    st.subheader("Discounts and Profitability")
    c5, c6 = st.columns(2)
    with c5:
        fig = px.box(filtered, x="Category", y="Discount", color="Category",
                     title="Discount Distribution by Category")
        chart_title(fig, "Discount Distribution by Category",
                    "Wider boxes mean more discount variation; watch categories with high medians.",
                    "Category", "Discount (0-1)")
        st.plotly_chart(fig, width="stretch")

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
        st.plotly_chart(fig, width="stretch")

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
        st.plotly_chart(fig, width="stretch")

    with c8:
        season = seasonality(filtered)
        fig = px.line(season, x="Month Name", y="Average Sales", markers=True,
                      title="Seasonality: Average Sales by Month")
        peak_season = season.loc[season["Average Sales"].idxmax(), "Month Name"] if not season.empty else "n/a"
        chart_title(fig, "Seasonality: Average Sales by Month",
                    f"{peak_season} has the highest average sales per order line.",
                    "Month", "Average Sales per Order Line")
        st.plotly_chart(fig, width="stretch")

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
            st.plotly_chart(fig, width="stretch")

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
        st.plotly_chart(fig, width="stretch")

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
