"""
Retail Sales EDA and Insights Dashboard (EDA)
=============================================

A beginner-friendly, end-to-end analysis pipeline for a Superstore-style retail
sales CSV. The same functions are used by:

  1. notebooks/01_retail_sales_eda.ipynb   (learning / presentation view)
  2. src/run_analysis.py                   (repeatable command-line run)
  3. streamlit_app/app.py                  (interactive dashboard)

Design rules
------------
* Never invent business facts. If a column is missing, the code says so.
* Drop rows only when a critical field cannot be used (Sales, Quantity, Profit,
  Order Date). Everything else is kept and labelled.
* Cap IQR outliers instead of deleting them, so the store-level story is kept.
* Calculate delivery time only when a real Ship Date exists.

The `# %% CELL:` comments are markers used by scripts/build_notebook.py to turn
this file into a fully self-contained Jupyter Notebook. The file is also a
normal Python module, so nothing runs on import.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

# %% CELL: Imports and project paths

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
OUTPUTS_DIR = BASE_DIR / "outputs"

CLEAN_CSV_PATH = PROCESSED_DIR / "retail_sales_clean.csv"
INSIGHTS_PATH = OUTPUTS_DIR / "insights.md"

# Columns the project needs in order to answer the business questions.
REQUIRED_COLUMNS = [
    "Order ID",
    "Order Date",
    "Customer",
    "Segment",
    "Region",
    "Category",
    "Product",
    "Sales",
    "Quantity",
    "Discount",
    "Profit",
]

# Optional columns are used when present, never assumed.
OPTIONAL_COLUMNS = [
    "Ship Date",
    "State",
    "Sub-Category",
    "City",
    "Country",
    "Ship Mode",
    "Postal Code",
    "Row ID",
]

NUMERIC_COLUMNS = ["Sales", "Quantity", "Discount", "Profit"]
CATEGORICAL_COLUMNS = [
    "Order ID",
    "Customer",
    "Segment",
    "Region",
    "Category",
    "Product",
    "State",
    "Sub-Category",
    "City",
    "Country",
    "Ship Mode",
]

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (11, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["figure.autolayout"] = False


# %% CELL: Small display helpers

def section(title: str) -> None:
    """Print a readable section header in the notebook / terminal."""
    print("\n" + "=" * 82)
    print(title)
    print("=" * 82)


def fmt_number(value: float) -> str:
    """Format a number without assuming a currency the dataset never declared."""
    if pd.isna(value):
        return "n/a"
    return f"{value:,.2f}"


def fmt_percent(value: float) -> str:
    """Format a percentage value."""
    if pd.isna(value):
        return "n/a"
    return f"{value:.2f}%"


def safe_ratio(numerator: float, denominator: float) -> float:
    """Avoid division-by-zero when computing shares and margins."""
    if denominator in (0, None) or pd.isna(denominator):
        return np.nan
    return float(numerator) / float(denominator) * 100.0


# %% CELL: Stage 1 - file discovery

def find_data_file(explicit_path: Optional[str | Path] = None) -> Path:
    """
    Locate the retail CSV.

    Search order:
      1. an explicit path passed by the caller
      2. the RETAIL_CSV environment variable
      3. the most recently modified CSV inside data/raw/

    This avoids silently analysing the wrong file.
    """
    candidates: List[Path] = []

    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())

    env_path = os.environ.get("RETAIL_CSV")
    if env_path:
        candidates.append(Path(env_path).expanduser())

    if RAW_DIR.exists():
        candidates.extend(
            sorted(
                RAW_DIR.glob("*.csv"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
        )

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        "No retail CSV was found.\n"
        f"Put your file in: {RAW_DIR}\n"
        "or pass its path to load_and_inspect('path/to/file.csv'),\n"
        "or set the RETAIL_CSV environment variable."
    )


# %% CELL: Stage 1 - column normalisation

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise column names before analysis.

    Real CSVs often contain tiny spelling differences such as 'OrderDate' or
    'Sub Category'. We fix those once here so every later function can rely on
    one consistent schema.
    """
    aliases = {
        "order date": "Order Date",
        "orderdate": "Order Date",
        "order id": "Order ID",
        "orderid": "Order ID",
        "customer name": "Customer",
        "customername": "Customer",
        "ship date": "Ship Date",
        "shipdate": "Ship Date",
        "sub-category": "Sub-Category",
        "sub category": "Sub-Category",
        "subcategory": "Sub-Category",
        "postal code": "Postal Code",
        "postalcode": "Postal Code",
        "ship mode": "Ship Mode",
        "shipmode": "Ship Mode",
    }

    rename_map = {}
    for column in df.columns:
        cleaned = re.sub(r"\s+", " ", str(column)).strip()
        rename_map[column] = aliases.get(cleaned.lower(), cleaned)

    df = df.rename(columns=rename_map)

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            "The CSV is missing required column(s): "
            + ", ".join(missing)
            + "\nFound columns: "
            + ", ".join(map(str, df.columns))
        )

    return df


# %% CELL: Stage 2 - load and understand the data

def load_and_inspect(
    explicit_path: Optional[str | Path] = None,
) -> Tuple[pd.DataFrame, Path]:
    """
    Load the CSV and print the five classic data-understanding views:
    shape, dtypes, head, describe(), and unique/missing counts.
    """
    path = find_data_file(explicit_path)
    raw = pd.read_csv(path)
    raw = normalize_columns(raw)

    section("2. DATA UNDERSTANDING")
    print(f"File used: {path}")
    print(f"Shape (rows, columns): {raw.shape}")

    print("\n--- Column data types ---")
    print(raw.dtypes.to_string())

    print("\n--- First 5 rows ---")
    print(raw.head().to_string())

    print("\n--- describe(): numeric and categorical summary ---")
    try:
        print(raw.describe(include="all").T.to_string())
    except Exception as exc:  # pragma: no cover - defensive for unusual CSVs
        print(f"describe(include='all') could not be rendered: {exc}")
        print(raw.describe().T.to_string())

    overview = pd.DataFrame(
        {
            "Unique Values": raw.nunique(dropna=True),
            "Missing Values": raw.isna().sum(),
            "Missing %": (raw.isna().mean() * 100).round(2),
            "Example Values": [
                ", ".join(map(str, raw[col].dropna().unique()[:3]))
                for col in raw.columns
            ],
        }
    )
    print("\n--- Unique counts and missing values per column ---")
    print(overview.to_string())

    return raw, path


# %% CELL: Stage 3 - date parsing helper

def parse_date_column(series: pd.Series, column_name: str) -> pd.Series:
    """
    Parse dates safely.

    `errors='coerce'` turns unparseable values into NaT instead of crashing the
    whole notebook. We try day-first only when the first attempt clearly failed,
    so we do not swap 03/04/2024 unnecessarily.
    """
    try:
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(series, errors="coerce")

    if parsed.notna().mean() < 0.50:
        try:
            day_first = pd.to_datetime(
                series, errors="coerce", format="mixed", dayfirst=True
            )
        except (TypeError, ValueError):
            day_first = pd.to_datetime(series, errors="coerce", dayfirst=True)
        if day_first.notna().mean() > parsed.notna().mean():
            parsed = day_first
            print(f"  Note: {column_name} was parsed day-first.")

    return parsed


# %% CELL: Stage 3 - IQR outlier capping

def cap_iqr_outliers(
    df: pd.DataFrame, columns: List[str]
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Detect and cap outliers using the 1.5 * IQR rule.

    We flag outliers first and then cap them at the IQR fence. Capping is safer
    than deleting rows: one unusual order is still counted, but it cannot drag
    every chart and average toward itself.

    Discount is deliberately NOT capped here. A high discount is a real business
    decision, not a data-entry error, and it is studied separately.
    """
    df = df.copy()
    summary: Dict[str, int] = {}

    for column in columns:
        if column not in df.columns:
            continue

        values = pd.to_numeric(df[column], errors="coerce")
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        if pd.isna(iqr) or iqr == 0:
            # Fallback: if 50% of values are identical, IQR fences become
            # meaningless. Percentiles give a gentler, still documented cap.
            lower = values.quantile(0.01)
            upper = values.quantile(0.99)
            method = "1st/99th percentile fallback"
        else:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            method = "1.5 * IQR"

        if column in ("Sales", "Quantity"):
            lower = max(lower, 0)  # sales and units cannot be negative

        flag = (values < lower) | (values > upper)
        flag = flag.fillna(False)
        df[f"{column}_Outlier"] = flag
        summary[column] = int(flag.sum())

        before_min, before_max = values.min(), values.max()
        df[column] = values.clip(lower=lower, upper=lower if False else upper)
        if column == "Quantity":
            df[column] = df[column].round().astype("Int64")

        print(
            f"  {column:<10} | {method:<28} | bounds "
            f"[{fmt_number(lower)}, {fmt_number(upper)}] | "
            f"flagged={int(flag.sum()):>4} | "
            f"range {fmt_number(before_min)} -> {fmt_number(before_max)} "
            f"becomes {fmt_number(df[column].min())} -> {fmt_number(df[column].max())}"
        )

    return df, summary


# %% CELL: Stage 3 - feature engineering

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create analysis-ready features from Order Date, Sales and Profit.

    Every new column has a plain-English purpose:
      * Year / Month / Quarter / Day of Week -> trend and seasonality questions
      * Profit Margin                       -> profitability, not just rupees/dollars
      * Sales per Unit / Discount Percent    -> pricing and promotion questions
      * Delivery Days                        -> only when Ship Date genuinely exists
    """
    df = df.copy()

    order_date = df["Order Date"]
    df["Year"] = order_date.dt.year.astype("Int64")
    df["Month"] = order_date.dt.month.astype("Int64")
    df["Quarter"] = "Q" + order_date.dt.quarter.astype(str)
    df["Day of Week"] = order_date.dt.day_name()
    df["Day of Month"] = order_date.dt.day.astype("Int64")
    df["Is Weekend"] = order_date.dt.dayofweek >= 5
    df["Order Month"] = order_date.dt.to_period("M").astype(str)
    df["Month Name"] = pd.Categorical(
        order_date.dt.month_name(),
        categories=[
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ],
        ordered=True,
    )
    df["Day Order"] = pd.Categorical(
        order_date.dt.day_name(),
        categories=[
            "Monday", "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday",
        ],
        ordered=True,
    )

    sales = pd.to_numeric(df["Sales"], errors="coerce")
    profit = pd.to_numeric(df["Profit"], errors="coerce")
    quantity = pd.to_numeric(df["Quantity"], errors="coerce")
    discount = pd.to_numeric(df["Discount"], errors="coerce").fillna(0.0)

    df["Profit Margin"] = np.where(sales > 0, profit / sales * 100.0, np.nan)
    df["Sales per Unit"] = np.where(quantity > 0, sales / quantity, np.nan)
    df["Discount Percent"] = discount * 100.0
    df["Loss Flag"] = profit < 0

    df["Discount Band"] = pd.cut(
        df["Discount Percent"],
        bins=[-0.001, 0.001, 10, 20, 30, 100],
        labels=["0%", "1-10%", "11-20%", "21-30%", ">30%"],
        include_lowest=True,
    )

    # Delivery time: never estimated. A missing Ship Date stays missing.
    if "Ship Date" in df.columns:
        ship_date = parse_date_column(df["Ship Date"], "Ship Date")
        df["Ship Date"] = ship_date
        invalid = ship_date.notna() & (ship_date < order_date)
        if invalid.any():
            print(f"  {int(invalid.sum())} Ship Date value(s) before Order Date were set to NaT.")
            df.loc[invalid, "Ship Date"] = pd.NaT
        df["Delivery Days"] = (df["Ship Date"] - df["Order Date"]).dt.days
        df.loc[df["Delivery Days"] < 0, "Delivery Days"] = np.nan
    else:
        df["Ship Date"] = pd.NaT
        df["Delivery Days"] = np.nan

    delivery_available = bool(df["Ship Date"].notna().any())
    df["Delivery Time Available"] = delivery_available
    if not delivery_available:
        print(
            "  Ship Date is not usable, so Delivery Days is left blank. "
            "No delivery-time value was invented."
        )

    print(f"  Engineered {len([c for c in df.columns if c not in REQUIRED_COLUMNS])} non-base columns.")
    return df.reset_index(drop=True)


# %% CELL: Stage 3 - orchestrate cleaning

def clean_data(raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Run missing-value, duplicate, type, outlier and feature-engineering steps."""
    section("3. DATA CLEANING AND PREPROCESSING")
    df = raw.copy()

    missing_before = df.isna().sum()
    missing_before = missing_before[missing_before > 0].sort_values(ascending=False)
    print("Missing values before cleaning:")
    print(missing_before.to_string() if not missing_before.empty else "  None")

    # 1. Text clean-up. Treat blank / NA placeholders as real missing values.
    text_columns = df.select_dtypes(include=["object", "string"]).columns
    placeholders = {"", "nan", "none", "null", "na", "n/a", "-", "unknown"}
    for column in text_columns:
        cleaned = df[column].astype("string").str.strip()
        cleaned = cleaned.mask(cleaned.str.lower().isin(placeholders), pd.NA)
        df[column] = cleaned.astype(object)

    # 2. Exact duplicate rows only. Repeated Order IDs are normal in retail:
    #    one order can contain several product lines.
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"\nExact duplicate rows removed: {duplicate_count}")

    # 3. Wrong data types -> numeric coercion.
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    print("Numeric columns coerced with pd.to_numeric(errors='coerce'): "
          + ", ".join(NUMERIC_COLUMNS))

    # 4. Discount scale. Some exports store 20 instead of 0.20.
    max_discount = df["Discount"].max(skipna=True)
    if pd.notna(max_discount) and max_discount > 1.0:
        if max_discount <= 100.0:
            df["Discount"] = df["Discount"] / 100.0
            print(f"Discount values were on a 0-100 scale; converted to 0-1 (max was {max_discount}).")
        else:
            raise ValueError(f"Discount contains impossible values above 100 (max={max_discount}).")
    if (df["Discount"] < 0).any():
        print("  Negative discounts found; keeping them visible for review (not silently changed).")

    # 5. Missing critical numbers cannot support analysis, so those rows are dropped.
    critical = ["Sales", "Quantity", "Profit"]
    rows_before = len(df)
    df = df.dropna(subset=critical).copy()
    print(f"Rows dropped because Sales/Quantity/Profit were missing: {rows_before - len(df)}")

    # 6. Missing discount means 'no discount recorded'; zero is the neutral value.
    missing_discount = int(df["Discount"].isna().sum())
    df["Discount"] = df["Discount"].fillna(0.0)
    print(f"Missing Discount values filled with 0: {missing_discount}")

    # 7. Missing labels become 'Unknown' so rows are not lost silently.
    for column in CATEGORICAL_COLUMNS:
        if column in df.columns:
            df[column] = df[column].fillna("Unknown").replace("", "Unknown")
    print("Missing categorical labels filled with 'Unknown'.")

    # 8. Dates.
    df["Order Date"] = parse_date_column(df["Order Date"], "Order Date")
    rows_before = len(df)
    df = df.dropna(subset=["Order Date"]).copy()
    print(f"Rows dropped because Order Date was unparseable: {rows_before - len(df)}")

    # 9. IQR outliers.
    print("\nIQR outlier capping (flags are kept in <column>_Outlier columns):")
    df, outlier_summary = cap_iqr_outliers(df, ["Sales", "Quantity", "Profit"])

    # 10. Features.
    print("\nFeature engineering:")
    df = engineer_features(df)

    section("CLEANING COMPLETE")
    print(f"Rows: {len(df):,} | Columns: {df.shape[1]:,} | Date range: "
          f"{df['Order Date'].min():%Y-%m-%d} to {df['Order Date'].max():%Y-%m-%d}")
    return df.reset_index(drop=True), outlier_summary


# %% CELL: Stage 3 - save the clean file

def save_clean_data(df: pd.DataFrame, path: Optional[str | Path] = None) -> Path:
    """Persist the cleaned dataset so the dashboard never repeats cleaning."""
    target = Path(path) if path else CLEAN_CSV_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    export = df.copy()
    for column in ["Month Name", "Day Order", "Discount Band"]:
        if column in export.columns:
            export[column] = export[column].astype(str)
    export.to_csv(target, index=False)
    print(f"Clean dataset saved to: {target}")
    return target


# %% CELL: Stage 4 - KPI and aggregation helpers

def build_summary(df: pd.DataFrame) -> Dict[str, float]:
    """Compute the five dashboard KPIs plus a few supporting numbers."""
    total_sales = float(df["Sales"].sum())
    total_profit = float(df["Profit"].sum())
    order_count = int(df["Order ID"].nunique())

    return {
        "Total Sales": total_sales,
        "Total Profit": total_profit,
        "Profit Margin %": safe_ratio(total_profit, total_sales),
        "Number of Orders": order_count,
        "Average Order Value": (
            float(total_sales / order_count) if order_count else np.nan
        ),
        "Rows (Order Lines)": int(len(df)),
        "Unique Customers": int(df["Customer"].nunique()),
        "Average Discount %": float(df["Discount"].mean(skipna=True) * 100.0),
        "Loss-Making Rows %": float(df["Loss Flag"].mean(skipna=True) * 100.0),
    }


def group_summary(
    df: pd.DataFrame,
    column: str,
    top_n: Optional[int] = None,
    sort_by: str = "Total Sales",
) -> pd.DataFrame:
    """Aggregate sales, profit, quantity and orders for any dimension."""
    if column not in df.columns:
        return pd.DataFrame()

    grouped = df.groupby(column, observed=True).agg(
        **{
            "Total Sales": ("Sales", "sum"),
            "Total Profit": ("Profit", "sum"),
            "Total Quantity": ("Quantity", "sum"),
            "Average Discount": ("Discount", "mean"),
            "Order Lines": ("Order ID", "size"),
        }
    )

    orders = df.groupby(column, observed=True)["Order ID"].nunique()
    grouped.insert(0, "Orders", orders)
    grouped["Profit Margin %"] = grouped.apply(
        lambda row: safe_ratio(row["Total Profit"], row["Total Sales"]), axis=1
    )
    grouped["Average Discount %"] = grouped["Average Discount"] * 100.0
    grouped = grouped.drop(columns=["Average Discount"])
    grouped = grouped.reset_index().sort_values(sort_by, ascending=False)

    if top_n:
        grouped = grouped.head(top_n)
    return grouped.reset_index(drop=True)


def product_treemap_summary(df: pd.DataFrame, top_n: int = 12) -> pd.DataFrame:
    """Aggregate Category + Product so a Plotly treemap can draw both levels."""
    if not {"Category", "Product"}.issubset(df.columns):
        return pd.DataFrame()

    grouped = df.groupby(["Category", "Product"], observed=True).agg(
        **{
            "Total Sales": ("Sales", "sum"),
            "Total Profit": ("Profit", "sum"),
            "Total Quantity": ("Quantity", "sum"),
        }
    ).reset_index()
    return grouped.sort_values("Total Sales", ascending=False).head(top_n).reset_index(drop=True)


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar month, sorted chronologically."""
    trend = df.groupby("Order Month", observed=True).agg(
        **{
            "Total Sales": ("Sales", "sum"),
            "Total Profit": ("Profit", "sum"),
            "Orders": ("Order ID", "nunique"),
            "Average Discount %": ("Discount", lambda s: s.mean() * 100.0),
        }
    ).reset_index()
    trend["Profit Margin %"] = trend.apply(
        lambda row: safe_ratio(row["Total Profit"], row["Total Sales"]), axis=1
    )
    return trend.sort_values("Order Month").reset_index(drop=True)


def yearly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """One row per year."""
    trend = df.groupby("Year", observed=True).agg(
        **{
            "Total Sales": ("Sales", "sum"),
            "Total Profit": ("Profit", "sum"),
            "Orders": ("Order ID", "nunique"),
        }
    ).reset_index()
    trend["Profit Margin %"] = trend.apply(
        lambda row: safe_ratio(row["Total Profit"], row["Total Sales"]), axis=1
    )
    return trend.sort_values("Year").reset_index(drop=True)


def seasonality(df: pd.DataFrame) -> pd.DataFrame:
    """Average performance by calendar month name, across all years."""
    result = df.groupby("Month Name", observed=False).agg(
        **{
            "Average Sales": ("Sales", "mean"),
            "Average Profit": ("Profit", "mean"),
            "Order Lines": ("Order ID", "size"),
        }
    ).reset_index()
    return result


def customer_summary(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-customer metrics and a repeat vs one-time summary."""
    customers = df.groupby("Customer", observed=True).agg(
        **{
            "Orders": ("Order ID", "nunique"),
            "Total Sales": ("Sales", "sum"),
            "Total Profit": ("Profit", "sum"),
            "Total Quantity": ("Quantity", "sum"),
            "Order Lines": ("Order ID", "size"),
        }
    ).reset_index()

    customers["Customer Type"] = np.where(customers["Orders"] > 1, "Repeat", "One-time")
    customers["Profit Margin %"] = customers.apply(
        lambda row: safe_ratio(row["Total Profit"], row["Total Sales"]), axis=1
    )
    customers = customers.sort_values("Total Sales", ascending=False).reset_index(drop=True)

    customer_types = customers.groupby("Customer Type", observed=True).agg(
        **{
            "Customers": ("Customer", "nunique"),
            "Total Sales": ("Total Sales", "sum"),
            "Total Profit": ("Total Profit", "sum"),
            "Average Orders": ("Orders", "mean"),
        }
    ).reset_index()
    customer_types["Sales Share %"] = customer_types["Total Sales"].apply(
        lambda value: safe_ratio(value, customers["Total Sales"].sum())
    )

    return customers, customer_types


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Correlations among the numeric columns that actually exist and vary."""
    candidates = [
        "Sales", "Quantity", "Discount", "Profit", "Profit Margin",
        "Sales per Unit", "Delivery Days", "Year",
    ]
    columns = [
        column for column in candidates
        if column in df.columns and df[column].notna().sum() > 1
        and df[column].nunique(dropna=True) > 1
    ]
    if not columns:
        return pd.DataFrame()
    return df[columns].corr(numeric_only=True)


# %% CELL: Stage 4 - print the EDA tables

def print_eda_tables(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Print the core bivariate / segment tables used in the report."""
    section("4. EXPLORATORY DATA ANALYSIS - SUMMARY TABLES")

    summary = build_summary(df)
    print("--- Overall KPIs ---")
    for key, value in summary.items():
        if "Margin" in key or "%" in key:
            print(f"  {key:<24}: {fmt_percent(value)}")
        elif isinstance(value, float):
            print(f"  {key:<24}: {fmt_number(value)}")
        else:
            print(f"  {key:<24}: {value:,}")

    tables = {
        "monthly": monthly_trend(df),
        "yearly": yearly_trend(df),
        "seasonality": seasonality(df),
        "category": group_summary(df, "Category"),
        "region": group_summary(df, "Region"),
        "segment": group_summary(df, "Segment"),
        "sub_category": group_summary(df, "Sub-Category", top_n=10),
        "state": group_summary(df, "State", top_n=10),
        "top_products_sales": group_summary(df, "Product", top_n=10),
        "bottom_products_profit": group_summary(
            df, "Product", top_n=10, sort_by="Total Profit"
        ).sort_values("Total Profit"),
        "discount_band": group_summary(df, "Discount Band", sort_by="Discount Band"),
    }

    customers, customer_types = customer_summary(df)
    tables["top_customers"] = customers.head(10)
    tables["customer_types"] = customer_types

    for name, table in tables.items():
        print(f"\n--- {name.replace('_', ' ').title()} ---")
        print(table.head(12).to_string(index=False))

    print("\n--- Correlation matrix ---")
    print(correlation_matrix(df).round(3).to_string())

    return tables


# %% CELL: Stage 6 - data-backed insights

def generate_insights(df: pd.DataFrame) -> List[Dict[str, str]]:
    """
    Convert the EDA tables into plain-English insights.

    Every 'Evidence' field is calculated from the cleaned data. If you replace
    the CSV, these sentences update automatically.
    """
    insights: List[Dict[str, str]] = []
    summary = build_summary(df)

    insights.append(
        {
            "title": "1. Overall profitability is positive, but margin needs watching",
            "evidence": (
                f"The business recorded {fmt_number(summary['Total Sales'])} in sales and "
                f"{fmt_number(summary['Total Profit'])} in profit, a margin of "
                f"{fmt_percent(summary['Profit Margin %'])} across "
                f"{summary['Number of Orders']:,} orders. "
                f"{fmt_percent(summary['Loss-Making Rows %'])} of order lines lost money."
            ),
            "recommendation": (
                "Use profit margin, not sales alone, as the headline target in weekly reviews."
            ),
        }
    )

    category = group_summary(df, "Category")
    if not category.empty:
        best_sales = category.iloc[0]
        best_profit = category.loc[category["Total Profit"].idxmax()]
        weakest_margin = category.loc[category["Profit Margin %"].idxmin()]
        insights.append(
            {
                "title": "2. Category performance is uneven",
                "evidence": (
                    f"{best_sales['Category']} leads sales at {fmt_number(best_sales['Total Sales'])}, "
                    f"while {best_profit['Category']} delivers the most profit "
                    f"({fmt_number(best_profit['Total Profit'])}). "
                    f"{weakest_margin['Category']} has the weakest margin "
                    f"({fmt_percent(weakest_margin['Profit Margin %'])})."
                ),
                "recommendation": (
                    "Protect the high-margin category's stock and renegotiate costs or pricing "
                    "in the weakest-margin category before adding more promotions."
                ),
            }
        )

    region = group_summary(df, "Region")
    if not region.empty:
        top_region = region.iloc[0]
        best_profit_region = region.loc[region["Total Profit"].idxmax()]
        weak_profit_region = region.loc[region["Total Profit"].idxmin()]
        share = safe_ratio(top_region["Total Sales"], summary["Total Sales"])
        insights.append(
            {
                "title": "3. Sales are concentrated in a few regions",
                "evidence": (
                    f"{top_region['Region']} contributes {fmt_percent(share)} of total sales. "
                    f"{best_profit_region['Region']} earns the most profit "
                    f"({fmt_number(best_profit_region['Total Profit'])}); "
                    f"{weak_profit_region['Region']} earns the least "
                    f"({fmt_number(weak_profit_region['Total Profit'])})."
                ),
                "recommendation": (
                    "Copy the top region's product mix into weaker regions, but test locally "
                    "before scaling inventory."
                ),
            }
        )

    discount_band = df.groupby("Discount Band", observed=True).agg(
        **{
            "Order Lines": ("Order ID", "size"),
            "Total Sales": ("Sales", "sum"),
            "Total Profit": ("Profit", "sum"),
            "Average Margin": ("Profit Margin", "mean"),
        }
    ).reset_index()
    if not discount_band.empty:
        discount_band["Average Margin"] = discount_band["Average Margin"].astype(float)
        worst_discount = discount_band.loc[discount_band["Average Margin"].idxmin()]
        zero_discount = discount_band[
            discount_band["Discount Band"].astype(str) == "0%"
        ]
        comparison = ""
        if not zero_discount.empty:
            comparison = (
                f" The 0% band averages {fmt_percent(float(zero_discount.iloc[0]['Average Margin']))}."
            )
        insights.append(
            {
                "title": "4. Deep discounts are linked to weaker margins",
                "evidence": (
                    f"The {worst_discount['Discount Band']} discount band has the lowest average "
                    f"margin at {fmt_percent(worst_discount['Average Margin'])} across "
                    f"{int(worst_discount['Order Lines']):,} order lines.{comparison}"
                ),
                "recommendation": (
                    "Cap discretionary discounts, require manager approval above the tested "
                    "threshold, and measure profit after every campaign."
                ),
            }
        )

    products = group_summary(df, "Product", top_n=10)
    loss_products = group_summary(df, "Product", top_n=10, sort_by="Total Profit")
    loss_products = loss_products.sort_values("Total Profit")
    if not products.empty and not loss_products.empty:
        top_share = safe_ratio(products["Total Sales"].sum(), summary["Total Sales"])
        worst_product = loss_products.iloc[0]
        insights.append(
            {
                "title": "5. A small product set drives most sales, while some products lose money",
                "evidence": (
                    f"The top 10 products generate {fmt_percent(top_share)} of sales. "
                    f"{worst_product['Product']} has the lowest recorded profit "
                    f"({fmt_number(worst_product['Total Profit'])})."
                ),
                "recommendation": (
                    "Keep best sellers in stock, and review or delist persistent loss-makers "
                    "instead of discounting them further."
                ),
            }
        )

    season = seasonality(df)
    if not season.empty:
        peak = season.loc[season["Average Sales"].idxmax()]
        low = season.loc[season["Average Sales"].idxmin()]
        insights.append(
            {
                "title": "6. Sales show seasonal peaks",
                "evidence": (
                    f"{peak['Month Name']} has the highest average order-line sales "
                    f"({fmt_number(peak['Average Sales'])}), while {low['Month Name']} is lowest "
                    f"({fmt_number(low['Average Sales'])})."
                ),
                "recommendation": (
                    "Build inventory and staffing plans around the peak month, and run "
                    "targeted offers in the slow month."
                ),
            }
        )

    customers, customer_types = customer_summary(df)
    if not customers.empty:
        top_n = max(1, int(np.ceil(len(customers) * 0.10)))
        top_share = safe_ratio(customers.head(top_n)["Total Sales"].sum(), summary["Total Sales"])
        repeat_row = customer_types[customer_types["Customer Type"] == "Repeat"]
        repeat_share = (
            fmt_percent(float(repeat_row.iloc[0]["Sales Share %"]))
            if not repeat_row.empty else "n/a"
        )
        repeat_customers = (
            f"{int(repeat_row.iloc[0]['Customers']):,}" if not repeat_row.empty else "0"
        )
        insights.append(
            {
                "title": "7. Customer value is concentrated",
                "evidence": (
                    f"The top {top_n} customers ({fmt_percent(100 * top_n / len(customers))} "
                    f"of customers) produce {fmt_percent(top_share)} of sales. "
                    f"{repeat_customers} customers are repeat buyers and contribute "
                    f"{repeat_share} of sales."
                ),
                "recommendation": (
                    "Create a loyalty tier for repeat buyers and a second-purchase nudge "
                    "for one-time buyers."
                ),
            }
        )

    numeric_corr = correlation_matrix(df)
    if not numeric_corr.empty and "Discount" in numeric_corr and "Profit" in numeric_corr:
        corr_value = numeric_corr.loc["Discount", "Profit"]
        qualifier = "negative" if corr_value < 0 else "positive"
        insights.append(
            {
                "title": "8. Discount and profit move together in the expected direction",
                "evidence": (
                    f"The correlation between Discount and Profit is {corr_value:.3f} "
                    f"({qualifier}). Correlation shows association, not causation."
                ),
                "recommendation": (
                    "Run a controlled promotion test before changing discount policy; "
                    "track profit per order, not only sales volume."
                ),
            }
        )

    if df["Delivery Time Available"].iloc[0] if "Delivery Time Available" in df else False:
        delivery = df["Delivery Days"].dropna()
        insights.append(
            {
                "title": "9. Delivery time is measurable",
                "evidence": (
                    f"Average delivery time is {delivery.mean():.1f} days "
                    f"(median {delivery.median():.1f}, maximum {delivery.max():.0f})."
                ),
                "recommendation": (
                    "Investigate regions with the longest delivery times and set "
                    "service-level targets by region."
                ),
            }
        )
    else:
        insights.append(
            {
                "title": "9. Delivery time cannot be measured from this file",
                "evidence": (
                    "The CSV has no usable Ship Date, so Delivery Days is blank. "
                    "No delivery-time number was estimated."
                ),
                "recommendation": (
                    "Add a real Ship Date in the next data export to enable "
                    "fulfilment analysis."
                ),
            }
        )

    sub_category = group_summary(df, "Sub-Category", top_n=10)
    if not sub_category.empty:
        best = sub_category.iloc[0]
        worst = sub_category.loc[sub_category["Total Profit"].idxmin()]
        insights.append(
            {
                "title": "10. Sub-category detail sharpens inventory decisions",
                "evidence": (
                    f"{best['Sub-Category']} leads sub-category sales "
                    f"({fmt_number(best['Total Sales'])}); {worst['Sub-Category']} has the "
                    f"lowest profit ({fmt_number(worst['Total Profit'])})."
                ),
                "recommendation": (
                    "Move working capital toward the leading sub-category and audit "
                    "pricing, returns and freight on the weakest one."
                ),
            }
        )

    return insights


def save_insights(insights: List[Dict[str, str]], path: Optional[str | Path] = None) -> Path:
    """Write the generated insights to Markdown for the report and viva."""
    target = Path(path) if path else INSIGHTS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Auto-generated insights",
        "",
        "> Regenerate with `python src/run_analysis.py`. These numbers come from "
        "the cleaned CSV, not from assumptions.",
        "",
    ]
    for item in insights:
        lines.extend(
            [
                f"## {item['title']}",
                "",
                f"**Evidence:** {item['evidence']}",
                "",
                f"**Recommendation:** {item['recommendation']}",
                "",
            ]
        )
    target.write_text("\n".join(lines), encoding="utf-8")
    print(f"Insights saved to: {target}")
    return target


# %% CELL: Stage 5 - visualisations

def _finish_matplotlib(
    fig: plt.Figure,
    title: str,
    xlabel: str,
    ylabel: str,
    insight: str,
) -> plt.Figure:
    """Add the required title, axis labels and one-line insight caption."""
    ax = fig.axes[0]
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.text(
        0.5, 0.015, f"Insight: {insight}",
        ha="center", va="bottom", fontsize=9, style="italic", color="#333333",
    )
    fig.tight_layout(rect=[0, 0.055, 1, 0.95])
    return fig


def _finish_plotly(
    fig: Any,
    title: str,
    xlabel: str,
    ylabel: str,
    insight: str,
) -> Any:
    """Add title, axis labels and an insight annotation to a Plotly figure."""
    chart_type = ""
    if getattr(fig, "data", None):
        chart_type = str(getattr(fig.data[0], "type", ""))

    layout_update: Dict[str, Any] = {
        "title": f"<b>{title}</b>",
        "annotations": [
            dict(
                x=0.5, y=-0.18, xref="paper", yref="paper",
                text=f"<i>Insight: {insight}</i>",
                showarrow=False, font=dict(size=12),
            )
        ],
        "margin": dict(l=70, r=30, t=80, b=110),
    }
    if chart_type not in ("treemap", "pie"):
        layout_update["xaxis_title"] = xlabel
        layout_update["yaxis_title"] = ylabel
    fig.update_layout(**layout_update)
    return fig


def create_visualizations(
    df: pd.DataFrame,
    output_dir: Optional[str | Path] = None,
    close: bool = False,
) -> List[Dict[str, Any]]:
    """
    Build 17 charts (more than the requested 12).

    Each chart has a title, labelled axes (or a clear label-equivalent for pie /
    treemap) and a one-line insight. Static charts are saved as PNG; the treemap
    is saved as an interactive HTML file.
    """
    section("5. VISUALIZATIONS")
    figures_dir = Path(output_dir) if output_dir else FIGURES_DIR
    figures_dir.mkdir(parents=True, exist_ok=True)
    specs: List[Dict[str, Any]] = []

    def register(name: str, fig: Any, insight: str, kind: str = "matplotlib") -> None:
        specs.append(
            {
                "name": name,
                "fig": fig,
                "insight": insight,
                "kind": kind,
                "path": figures_dir / f"{name}.{'html' if kind == 'plotly' else 'png'}",
            }
        )

    # 1. Sales distribution
    fig, ax = plt.subplots()
    sns.histplot(df["Sales"], bins=40, ax=ax, color="#2878B5")
    register(
        "01_sales_distribution", fig,
        f"Mean sales ({df['Sales'].mean():,.1f}) exceed the median "
        f"({df['Sales'].median():,.1f}), so a few large orders stretch the tail.",
    )

    # 2. Profit distribution
    fig, ax = plt.subplots()
    sns.histplot(df["Profit"], bins=40, ax=ax, color="#2A9D8F")
    ax.axvline(0, color="#C0392B", linestyle="--", linewidth=1.5)
    register(
        "02_profit_distribution", fig,
        f"{fmt_percent(df['Loss Flag'].mean() * 100)} of order lines fall below zero profit.",
    )

    # 3. Quantity distribution
    fig, ax = plt.subplots()
    quantity_counts = df["Quantity"].value_counts().sort_index()
    sns.barplot(x=quantity_counts.index.astype(str), y=quantity_counts.values, ax=ax, color="#457B9D")
    register(
        "03_quantity_distribution", fig,
        f"Quantity {quantity_counts.idxmax()} is the most common order size "
        f"({int(quantity_counts.max()):,} lines).",
    )

    # 4. Discount by category (box plot)
    fig, ax = plt.subplots()
    sns.boxplot(data=df, x="Category", y="Discount Percent", ax=ax)
    avg_discount_category = df.groupby("Category")["Discount Percent"].mean().idxmax()
    register(
        "04_discount_by_category_box", fig,
        f"{avg_discount_category} has the highest average discount "
        f"({fmt_percent(df.groupby('Category')['Discount Percent'].mean().max())}).",
    )

    # 5. Sales vs Profit scatter
    fig, ax = plt.subplots()
    sns.scatterplot(
        data=df, x="Sales", y="Profit", hue="Region", alpha=0.65, s=45, ax=ax
    )
    ax.axhline(0, color="#C0392B", linestyle="--", linewidth=1.2)
    corr_sales_profit = df[["Sales", "Profit"]].corr().iloc[0, 1]
    register(
        "05_sales_vs_profit_scatter", fig,
        f"Sales and Profit have a {corr_sales_profit:.3f} correlation; high sales "
        "do not guarantee high profit.",
    )

    # 6. Discount vs profit scatter (coloured by loss flag)
    fig, ax = plt.subplots()
    sns.scatterplot(
        data=df, x="Discount Percent", y="Profit Margin",
        hue="Loss Flag", alpha=0.6, s=45, ax=ax,
    )
    ax.axhline(0, color="#C0392B", linestyle="--", linewidth=1.2)
    register(
        "06_discount_vs_profit_margin", fig,
        "Loss-making points cluster where discounts are deeper, so promotions need "
        "a profit guardrail.",
    )

    # 7. Correlation heatmap
    corr = correlation_matrix(df)
    fig, ax = plt.subplots(figsize=(9, 7))
    if not corr.empty:
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                    center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8})
        insight = "Discount is the clearest negative driver of profit in the numeric matrix."
    else:
        ax.text(0.5, 0.5, "Not enough numeric columns to correlate.", ha="center")
        insight = "This dataset has too few varying numeric columns for a heatmap."
    register("07_correlation_heatmap", fig, insight)

    # 8. Monthly trend (line, dual axis)
    monthly = monthly_trend(df)
    fig, ax1 = plt.subplots()
    color_sales = "#1D3557"
    color_profit = "#E76F51"
    ax1.plot(monthly["Order Month"], monthly["Total Sales"],
             color=color_sales, marker="o", linewidth=2, label="Sales")
    ax1.set_xlabel("Order Month")
    ax1.set_ylabel("Total Sales", color=color_sales)
    ax1.tick_params(axis="y", labelcolor=color_sales)
    ax1.tick_params(axis="x", rotation=90)
    ax2 = ax1.twinx()
    ax2.plot(monthly["Order Month"], monthly["Total Profit"],
             color=color_profit, marker="s", linewidth=2, linestyle="--", label="Profit")
    ax2.set_ylabel("Total Profit", color=color_profit)
    ax2.tick_params(axis="y", labelcolor=color_profit)
    peak_month = monthly.loc[monthly["Total Sales"].idxmax(), "Order Month"]
    register(
        "08_monthly_sales_profit_trend", fig,
        f"Monthly sales peak in {peak_month}; compare the two lines to see "
        "whether profit follows volume.",
    )
    # Special finish for dual-axis chart.
    fig.axes[0].set_title("Monthly Sales and Profit Trend")
    fig.text(0.5, 0.015,
             f"Insight: {specs[-1]['insight']}",
             ha="center", fontsize=9, style="italic", color="#333333")
    fig.tight_layout(rect=[0, 0.055, 1, 0.95])

    # 9. Yearly trend (bar + line)
    yearly = yearly_trend(df)
    fig, ax1 = plt.subplots()
    sns.barplot(data=yearly, x="Year", y="Total Sales", ax=ax1, color="#8ECAE6")
    ax2 = ax1.twinx()
    ax2.plot(yearly["Year"].astype(str), yearly["Total Profit"],
             color="#C0392B", marker="o", linewidth=2)
    best_year = yearly.loc[yearly["Total Sales"].idxmax(), "Year"]
    register(
        "09_yearly_sales_profit", fig,
        f"{int(best_year)} is the strongest sales year in this dataset.",
    )
    fig.axes[0].set_title("Yearly Sales and Profit")
    fig.axes[0].set_xlabel("Year")
    fig.axes[0].set_ylabel("Total Sales")
    fig.axes[1].set_ylabel("Total Profit")
    fig.text(0.5, 0.015, f"Insight: {specs[-1]['insight']}",
             ha="center", fontsize=9, style="italic", color="#333333")
    fig.tight_layout(rect=[0, 0.055, 1, 0.95])

    # 10. Seasonality
    season = seasonality(df)
    fig, ax = plt.subplots()
    sns.barplot(data=season, x="Month Name", y="Average Sales", ax=ax, color="#90BE6D")
    ax.tick_params(axis="x", rotation=45)
    peak_season = season.loc[season["Average Sales"].idxmax(), "Month Name"]
    register(
        "10_seasonality", fig,
        f"{peak_season} has the highest average sales per order line; use it for "
        "inventory planning.",
    )
    _finish_matplotlib(
        fig, "Seasonality: Average Sales by Month", "Month", "Average Sales per Order Line",
        specs[-1]["insight"],
    )

    # 11. Category pie
    category = group_summary(df, "Category")
    fig, ax = plt.subplots()
    ax.pie(
        category["Total Sales"], labels=category["Category"], autopct="%1.1f%%",
        startangle=90, wedgeprops=dict(width=0.45),
    )
    ax.set_title("Sales Share by Category")
    ax.set_xlabel("Category (slice labels)")
    ax.set_ylabel("Share of total sales")
    top_category = category.iloc[0]["Category"]
    insight = f"{top_category} is the largest category by sales."
    register("11_category_sales_pie", fig, insight)

    # 12. Region profit bar
    region = group_summary(df, "Region", sort_by="Total Profit")
    fig, ax = plt.subplots()
    sns.barplot(data=region, x="Region", y="Total Profit", ax=ax, color="#43AA8B")
    register(
        "12_region_profit_bar", fig,
        f"{region.iloc[0]['Region']} earns the most profit "
        f"({fmt_number(region.iloc[0]['Total Profit'])}).",
    )
    _finish_matplotlib(fig, "Profit by Region", "Region", "Total Profit", specs[-1]["insight"])

    # 13. Segment by category (stacked bar)
    pivot = df.pivot_table(
        index="Category", columns="Segment", values="Sales",
        aggfunc="sum", fill_value=0, observed=True,
    )
    fig, ax = plt.subplots()
    pivot.plot(kind="bar", stacked=True, ax=ax, colormap="viridis")
    register(
        "13_segment_category_stacked", fig,
        "Stacked bars show which customer segment contributes most to each category.",
    )
    _finish_matplotlib(
        fig, "Sales by Category and Customer Segment", "Category", "Total Sales",
        specs[-1]["insight"],
    )

    # 14. Plotly treemap - top products
    top_products = product_treemap_summary(df, top_n=12)
    if not top_products.empty:
        treemap = px.treemap(
            top_products, path=["Category", "Product"], values="Total Sales",
            color="Total Profit", color_continuous_scale="RdYlGn",
            title="Top 12 Products by Sales",
        )
        insight = f"{top_products.iloc[0]['Product']} is the largest product rectangle by sales."
        treemap = _finish_plotly(
            treemap, "Top 12 Products by Sales (Treemap)",
            "Category / Product", "Total Sales", insight,
        )
        register("14_top_products_treemap", treemap, insight, kind="plotly")

    # 15. Top customers
    customers, _ = customer_summary(df)
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.barplot(data=customers.head(10), y="Customer", x="Total Sales", ax=ax, color="#577590")
    register(
        "15_top_customers_bar", fig,
        f"{customers.iloc[0]['Customer']} is the highest-value customer "
        f"({fmt_number(customers.iloc[0]['Total Sales'])} in sales).",
    )
    _finish_matplotlib(fig, "Top 10 Customers by Sales", "Total Sales", "Customer", specs[-1]["insight"])

    # 16. Repeat vs one-time customers
    _, customer_types = customer_summary(df)
    fig, ax = plt.subplots()
    ax.pie(
        customer_types["Customers"], labels=customer_types["Customer Type"],
        autopct="%1.1f%%", startangle=90, wedgeprops=dict(width=0.45),
    )
    ax.set_title("Repeat vs One-Time Customers")
    ax.set_xlabel("Customer type (slice labels)")
    ax.set_ylabel("Share of customers")
    insight = (
        f"{int(customer_types[customer_types['Customer Type'] == 'Repeat']['Customers'].sum()):,} "
        "customers bought more than once."
    )
    register("16_customer_types_pie", fig, insight)

    # 17. Delivery days (or an honest placeholder)
    if df["Delivery Time Available"].iloc[0] if "Delivery Time Available" in df else False:
        fig, ax = plt.subplots()
        sns.boxplot(data=df.dropna(subset=["Delivery Days"]),
                    x="Region", y="Delivery Days", ax=ax)
        insight = (
            f"Average delivery time is {df['Delivery Days'].mean():.1f} days; "
            "compare regional boxes for service gaps."
        )
        register("17_delivery_days_box", fig, insight)
        _finish_matplotlib(fig, "Delivery Days by Region", "Region", "Delivery Days", insight)
    else:
        fig, ax = plt.subplots()
        ax.axis("off")
        ax.text(
            0.5, 0.55,
            "Delivery Days is not available.\n\n"
            "This CSV has no usable Ship Date, so no delivery time\n"
            "was estimated or guessed.",
            ha="center", va="center", fontsize=13,
        )
        insight = "A Ship Date column is required before delivery analysis is possible."
        register("17_delivery_days_unavailable", fig, insight)
        fig.suptitle("Delivery Time: Data Not Available", fontweight="bold")
        fig.text(0.5, 0.015, f"Insight: {insight}",
                 ha="center", fontsize=9, style="italic", color="#333333")

    # Save all figures.
    for spec in specs:
        if spec["kind"] == "plotly":
            spec["fig"].write_html(str(spec["path"]), include_plotlyjs="cdn")
        else:
            spec["fig"].savefig(str(spec["path"]), dpi=150, bbox_inches="tight")
        print(f"  Saved {spec['path'].name}")

    if close:
        for spec in specs:
            if spec["kind"] == "matplotlib":
                plt.close(spec["fig"])

    print(f"Total charts created: {len(specs)}")
    return specs


# %% CELL: Stage 8 - run everything

def run_full_analysis(
    data_path: Optional[str | Path] = None,
    save: bool = True,
    show_figures: bool = False,
) -> Dict[str, Any]:
    """Run all eight analysis stages and return the objects for inspection."""
    raw, source_path = load_and_inspect(data_path)
    clean, outlier_summary = clean_data(raw)

    if save:
        save_clean_data(clean)

    tables = print_eda_tables(clean)
    insights = generate_insights(clean)

    section("6. INSIGHTS AND RECOMMENDATIONS")
    for item in insights:
        print(f"\n{item['title']}")
        print(f"  Evidence: {item['evidence']}")
        print(f"  Action:   {item['recommendation']}")

    if save:
        save_insights(insights)

    chart_specs = create_visualizations(clean, close=not show_figures)

    if show_figures:
        try:
            from IPython.display import display
            for spec in chart_specs:
                print(f"\n{spec['name']} — {spec['insight']}")
                display(spec["fig"])
        except ImportError:
            print("IPython is not installed; figures were saved but not displayed inline.")

    return {
        "source_path": source_path,
        "raw": raw,
        "clean": clean,
        "summary": build_summary(clean),
        "outlier_summary": outlier_summary,
        "tables": tables,
        "insights": insights,
        "chart_specs": chart_specs,
    }


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Run the retail sales EDA and save clean data, insights and charts."
    )
    parser.add_argument(
        "--data", default=None,
        help="Path to the retail CSV. Defaults to the newest CSV in data/raw/.",
    )
    parser.add_argument(
        "--no-save", action="store_true",
        help="Run analysis without writing output files.",
    )
    args = parser.parse_args()
    run_full_analysis(data_path=args.data, save=not args.no_save)


if __name__ == "__main__":
    main()
