# Retail Sales EDA and Insights Dashboard (EDA)

**Author:** [arshxaryan](https://github.com/arshxaryan)

A complete, beginner-friendly college project that turns a Superstore-style retail CSV into cleaned data, exploratory analysis, charts, business insights, and an interactive Streamlit dashboard.

## 1) Project setup

### Problem statement
Retail teams often look at sales totals and assume the business is healthy. In reality, high sales can hide low-margin products, aggressive discounts, regional weaknesses, and loss-making orders. This project analyzes retail order data to understand what is selling, what is profitable, and where the business should act.

### Objectives
- Load and understand a retail sales dataset.
- Clean data quality issues (missing values, duplicates, wrong types, outliers).
- Engineer useful features for time, margin, and delivery analysis.
- Perform EDA with clear tables and visualizations.
- Generate data-backed insights and actionable recommendations.
- Deliver an interactive Streamlit dashboard for non-technical users.

### Key business questions (7)
1. **What is the overall business performance?** Total sales, profit, margin, orders, and average order value.
2. **Which categories and products drive or damage profit?** Identify top/bottom products and categories.
3. **How do discounts affect profitability?** Check whether higher discounts correlate with lower profit/margin.
4. **Which regions and segments perform best?** Compare sales/profit by Region, State, Segment.
5. **Are there time trends or seasonality?** Monthly/yearly sales and profit patterns.
6. **Who are the most valuable customers?** Top customers and repeat vs one-time buyers.
7. **Can we measure delivery performance?** Delivery time is calculated only when `Ship Date` is present.

## 2) Folder structure

```text
Retail Sales EDA and Insights Dashboard (EDA)/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                        # Put your CSV here
│   │   └── .gitkeep
│   └── processed/
│       ├── .gitkeep
│       └── retail_sales_clean.csv  # Generated
├── notebooks/
│   └── 01_retail_sales_eda.ipynb   # Step-by-step beginner notebook
├── outputs/
│   ├── figures/                    # PNG/HTML charts (generated)
│   └── insights.md                 # Generated insights
├── scripts/
│   └── build_notebook.py           # Rebuilds notebook from pipeline
├── src/
│   ├── __init__.py
│   ├── retail_pipeline.py          # Core reusable EDA pipeline
│   └── run_analysis.py             # CLI runner
├── streamlit_app/
│   └── app.py                      # Interactive dashboard
└── docs/
    ├── project_report_outline.md
    ├── presentation_outline.md
    └── viva_questions.md
```

## 3) Dataset

Place your CSV in `data/raw/`. The pipeline auto-detects the newest CSV there, or you can pass `--data` / set `RETAIL_CSV`.

### Expected columns
Required:

| Column | Why it matters |
|---|---|
| `Order ID` | Identifies orders; used for order count and repeat-customer logic. |
| `Order Date` | Enables time trends, seasonality, and date features. |
| `Customer` | Customer-level analysis. |
| `Segment` | Segment comparison (Consumer/Corporate/Home Office). |
| `Region` | Regional performance. |
| `Category` | Category-level sales/profit. |
| `Product` | Product ranking and loss-makers. |
| `Sales` | Revenue metric. |
| `Quantity` | Units sold. |
| `Discount` | Promotion/pricing impact. |
| `Profit` | Actual business outcome. |

Optional (used when present): `Ship Date`, `State`, `Sub-Category`, `City`, `Country`, `Ship Mode`, `Postal Code`.

> **Delivery time rule:** `Delivery Days` is calculated only when `Ship Date` is present and valid. If missing, it is left blank and the limitation is reported—no values are invented.

## 4) Setup and run

### Create environment and install dependencies
```powershell
cd "Retail Sales EDA and Insights Dashboard (EDA)"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run the full analysis (script)
```powershell
# Auto-detect newest CSV in data/raw/
py src/run_analysis.py

# Or point to a specific file
py src/run_analysis.py --data "data/raw/your_file.csv"
```

This generates:
- `data/processed/retail_sales_clean.csv`
- `outputs/insights.md`
- `outputs/figures/*.png` and `outputs/figures/14_top_products_treemap.html`

### Run the notebook
```powershell
jupyter notebook notebooks/01_retail_sales_eda.ipynb
```
Run cells top-to-bottom. The final cell runs the whole pipeline and displays charts.

### Run the Streamlit dashboard
```powershell
streamlit run streamlit_app/app.py
```

Dashboard features:
- **Sidebar filters:** date range, region, category, segment.
- **KPI cards:** Total Sales, Total Profit, Profit Margin, Number of Orders, Average Order Value.
- **Interactive Plotly charts:** trend, category/region/segment, discount, scatter, top products, seasonality, treemap, customer type.
- **Download:** filtered CSV export button.

## 5) What each stage does (and why)

| Stage | What | Why |
|---|---|---|
| Data understanding | shape, dtypes, head, describe, unique/missing counts | You can't clean what you haven't inspected. |
| Missing values | Drop rows missing critical fields; fill discount with 0; label unknown categories | Prevents bad math while preserving useful rows. |
| Duplicates | Remove exact duplicate rows only | Duplicate order lines can be real; exact row duplicates are usually errors. |
| Data types | `pd.to_numeric(..., errors='coerce')`, date parsing | Math and time-series fail on object/string columns. |
| Outliers (IQR) | Flag and cap Sales/Quantity/Profit at 1.5×IQR fences | Keeps records but prevents extreme values from distorting averages/charts. |
| Feature engineering | Year, Month, Quarter, Day of Week, Profit Margin, Delivery Days | Makes business questions answerable. |
| EDA | Univariate, bivariate, multivariate, time series, segment, customer | Moves from "what happened" to "why it happened". |
| Visualizations | 17 charts with title, labels, insight | Communicates evidence clearly. |
| Insights | 8-10 data-backed insights + recommendations | Turns analysis into decisions. |

## 6) Notes for beginners

- **Do not delete outliers blindly.** We cap them and keep flags so you can audit.
- **Correlation is not causation.** Discount and profit may move together, but run an experiment before changing policy.
- **A repeated Order ID is normal.** One order can contain multiple products.
- **Profit margin matters more than sales alone.** A big sale with a big discount can lose money.

## 7) Documentation

- `docs/project_report_outline.md` — abstract, introduction, dataset, methodology, results, conclusion, future scope.
- `docs/presentation_outline.md` — 8-slide presentation outline.
- `docs/viva_questions.md` — 10 likely viva questions with short answers.

## 8) Reproducibility

The notebook is generated from `src/retail_pipeline.py` to keep code and teaching in sync:

```powershell
py scripts/build_notebook.py
```

If you edit the pipeline, rebuild the notebook before submitting.

## 9) Deployment

See `DEPLOYMENT.md` for step-by-step hosting instructions (Streamlit Community Cloud, Render, or any Python host) and how to set `LLM_API_KEY` securely.

> This is a Python/Streamlit app. It cannot run on a plain static HTML site; the host must support Python.
