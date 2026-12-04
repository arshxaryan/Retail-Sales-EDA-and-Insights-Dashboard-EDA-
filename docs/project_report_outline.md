# Project Report Outline

**Title:** Retail Sales EDA and Insights Dashboard (EDA)  
**Author:** [arshxaryan](https://github.com/arshxaryan)  
**Tech Stack:** Python, pandas, numpy, matplotlib, seaborn, plotly, Jupyter Notebook, Streamlit

---

## 1. Abstract
- **Context:** Retail businesses generate large order-level data, but raw data is not directly useful for decisions.
- **Problem:** Managers need to understand sales, profit, discount impact, regional performance, and customer behavior.
- **Approach:** Load a Superstore-style CSV, clean and preprocess it, engineer features, perform EDA, visualize patterns, and build a Streamlit dashboard.
- **Key outputs:** Clean dataset, 17 charts, 8-10 data-backed insights, actionable recommendations, and an interactive dashboard.
- **Conclusion (fill after run):** Summarize total sales/profit, strongest/weakest areas, and the main discount/profit finding from your actual CSV.

## 2. Introduction
### 2.1 Background
- Retail analytics uses historical transaction data to improve pricing, inventory, marketing, and operations.
- EDA (Exploratory Data Analysis) is the step where we "interview" the data before making claims or models.

### 2.2 Problem Statement
- Sales growth alone can be misleading if discounts reduce profit.
- The project identifies where revenue comes from, where profit leaks, and what actions can improve performance.

### 2.3 Objectives
- Ensure data quality through systematic cleaning.
- Analyze sales/profit by time, product, category, region, segment, and customer.
- Quantify discount impact on profit.
- Communicate findings through charts and a dashboard.

### 2.4 Scope
- Descriptive and diagnostic analytics (EDA).
- No predictive model in this version; future scope includes forecasting.

## 3. Dataset Description
| Field | Description | Type | Notes |
|---|---|---:|---|
| Order ID | Unique order identifier | object | Repeats across product lines |
| Order Date | Date order placed | datetime | Parsed with coercion; unparseable rows dropped |
| Customer | Customer name/id | object | Missing filled as Unknown |
| Segment | Customer segment | object | Consumer/Corporate/Home Office etc. |
| Region | Sales region | object | Used for regional comparison |
| Category | Product category | object | High-level grouping |
| Product | Product name | object | Used for top/bottom analysis |
| Sales | Revenue amount | float | Critical; missing rows dropped |
| Quantity | Units sold | int | Critical; capped by IQR |
| Discount | Discount fraction | float | 0-1 scale; 0-100 converted if detected |
| Profit | Profit/loss amount | float | Can be negative; capped by IQR |
| Ship Date (optional) | Shipping date | datetime | Delivery Days computed only if present |

**Data quality checks:** shape, dtypes, head, describe, unique counts, missing-value %, duplicate rows, invalid dates, outlier flags.

## 4. Methodology
### 4.1 Data Understanding
- Inspect structure and summary statistics.
- Identify missing values, data types, and candidate keys.

### 4.2 Data Cleaning & Preprocessing
- **Missing values:** critical numeric/date fields dropped; discount missing -> 0; categorical missing -> "Unknown".
- **Duplicates:** exact duplicate rows removed.
- **Wrong types:** numeric coercion; date parsing with `errors='coerce'` and dayfirst fallback.
- **Outliers:** IQR method (`Q1 - 1.5*IQR`, `Q3 + 1.5*IQR`), flag + cap for Sales/Quantity/Profit; discount not capped.
- **Feature engineering:** Year, Month, Quarter, Day of Week, Profit Margin, Sales per Unit, Discount %, Discount Band, Loss Flag, Delivery Days (if Ship Date exists).

### 4.3 Exploratory Data Analysis
- **Univariate:** distributions of Sales, Profit, Quantity, Discount.
- **Bivariate/Multivariate:** Sales vs Profit, Discount vs Profit/Margin, correlation heatmap.
- **Time series:** monthly/yearly trends and seasonality.
- **Segment analysis:** category, sub-category, product, region, state, segment.
- **Customer analysis:** top customers, repeat vs one-time.

### 4.4 Visualization & Dashboard
- Static charts: matplotlib/seaborn PNGs.
- Interactive charts: Plotly in notebook and Streamlit.
- Dashboard: sidebar filters, KPI cards, charts, filtered CSV download.

## 5. Results / Findings
*Replace placeholders after running `py src/run_analysis.py` on your CSV.*

- **Overall:** Total Sales = ___, Total Profit = ___, Profit Margin = ___%, Orders = ___, AOV = ___.
- **Category:** Best sales category = ___; best profit category = ___; weakest margin = ___.
- **Region/State:** Top region = ___; weakest profit region/state = ___.
- **Discounts:** Discount-Profit correlation = ___; highest-loss discount band = ___.
- **Time:** Peak month/year = ___; low season = ___.
- **Products:** Top 10 products contribute ___% of sales; worst loss product = ___.
- **Customers:** Top X% customers contribute ___% of sales; repeat customers = ___.

Include chart references from `outputs/figures/`.

## 6. Conclusion
- Summarize the main business story in 3-5 sentences.
- State which finding is most actionable (usually discount control, loss-making SKUs, or regional focus).
- Acknowledge limitations: observational EDA, possible missing Ship Date, outlier capping choices, single dataset snapshot.

## 7. Future Scope
- Add forecasting (ARIMA/Prophet) for sales and demand.
- Build a profit-simulation tool for discount scenarios.
- Add customer RFM segmentation and churn analysis.
- Connect live database/API instead of static CSV.
- Add automated tests and data validation (Great Expectations/Pandera).
