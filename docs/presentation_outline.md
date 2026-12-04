# 8-Slide Presentation Outline

**Project:** Retail Sales EDA and Insights Dashboard (EDA)  
**Presenter:** [arshxaryan](https://github.com/arshxaryan)

---

## Slide 1 — Title & Problem
- **Title:** Retail Sales EDA and Insights Dashboard
- **Subtitle:** Turning raw retail orders into actionable business insights
- **Visual:** Project title, author, tech stack icons/logos.
- **Speaker note:** "Sales alone can be misleading; this project focuses on both sales and profit."

## Slide 2 — Dataset & Objectives
- **Dataset:** Superstore-style CSV (Order ID, Order Date, Customer, Segment, Region, Category, Product, Sales, Quantity, Discount, Profit, optional Ship Date/State/Sub-Category).
- **Objectives:** Clean data, explore patterns, visualize trends, recommend actions.
- **Business questions:** profit drivers, discount impact, regional/segment performance, seasonality, customer value.
- **Visual:** Small table of key columns.

## Slide 3 — Data Cleaning & Feature Engineering
- Missing values: critical rows dropped; discount missing -> 0; categories -> "Unknown".
- Duplicates: exact duplicates removed.
- Types/dates: numeric coercion, date parsing with `errors='coerce'`.
- Outliers: IQR flag + cap (Sales/Quantity/Profit).
- Features: Year, Month, Quarter, Day of Week, Profit Margin, Delivery Days (only if Ship Date exists).
- **Visual:** Before/after data quality table.

## Slide 4 — Overall Performance (KPIs)
- KPI cards: Total Sales, Total Profit, Profit Margin %, Orders, Average Order Value.
- **Visual:** Screenshot of Streamlit KPI row or summary table.
- **Insight:** "The business generates ___ sales, but margin is ___%, so profitability needs monitoring."

## Slide 5 — Trends & Seasonality
- Charts: Monthly sales/profit trend, yearly trend, seasonality by month.
- **Visual:** `08_monthly_sales_profit_trend.png`, `10_seasonality.png`.
- **Insight:** Identify peak month/year and slow periods for inventory/staff planning.

## Slide 6 — Discounts, Products & Regions
- Charts: Discount vs Profit scatter, correlation heatmap, top/bottom products, region profit.
- **Visual:** `06_discount_vs_profit_margin.png`, `12_region_profit_bar.png`, `15_top_customers_bar.png` or product chart.
- **Insight:** "High discounts often align with low/negative profit; some products sell well but lose money."

## Slide 7 — Recommendations & Dashboard
- **Recommendations:**
  - Cap deep discounts; approve high-discount deals.
  - Promote high-margin categories/products.
  - Focus inventory on top regions/peak months.
  - Build repeat-customer loyalty offers.
- **Visual:** Streamlit dashboard screenshot with filters.
- **Insight:** "The dashboard lets stakeholders filter by date/region/category/segment and download data."

## Slide 8 — Conclusion & Future Scope
- **Conclusion:** EDA revealed where sales and profit align/diverge; data cleaning made the results trustworthy.
- **Limitations:** Observational data, possible missing Ship Date, single snapshot.
- **Future scope:** forecasting, discount simulation, RFM segmentation, live data pipeline.
- **Closing:** "Thank you — questions?"
