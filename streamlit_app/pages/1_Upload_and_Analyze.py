"""
Upload & Analyze page
---------------------
Lets users upload any CSV, runs automatic EDA without hardcoded column names,
answers natural-language questions via an LLM, and offers downloads.
"""

from __future__ import annotations

import io
import re
import traceback
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Page config (safe in multipage apps)
# ---------------------------------------------------------------------------
try:
    st.set_page_config(page_title="Upload & Analyze", page_icon=":mag:", layout="wide")
except Exception:
    # set_page_config can only be called once per app run in some cases.
    pass

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"], .stMarkdown, p, label, span, div { font-family: 'Inter', sans-serif; }
    .stApp { background: radial-gradient(circle at top, #16263d 0%, #0f172a 45%, #0b1220 100%); color: #E5EEF7; }
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px; }
    .hero {
        background: linear-gradient(120deg, #0f2f52 0%, #1d4e89 45%, #0f9f9a 100%);
        color: white; padding: 1.8rem 2rem; border-radius: 22px; margin-bottom: 1.2rem;
        box-shadow: 0 18px 40px rgba(0,0,0,0.28); border: 1px solid rgba(255,255,255,0.08);
    }
    .hero h1 { margin: 0; font-size: 2.05rem; font-weight: 800; color: #fff !important; }
    .hero p { margin: .55rem 0 0 0; opacity: .96; color: #dbeafe !important; }
    .hero-badge { display:inline-block; background:rgba(255,255,255,0.12); border:1px solid rgba(255,255,255,0.18); color:#fff; padding:0.28rem 0.7rem; border-radius:999px; font-size:0.78rem; font-weight:600; margin-bottom:0.8rem; }

    /* Sidebar dark blue theme + visibility */
    section[data-testid="stSidebar"] { background: linear-gradient(180deg, #102a43 0%, #163a5f 100%) !important; border-right:1px solid #274c6d; }
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div, section[data-testid="stSidebar"] small,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] * { color:#F1F5F9 !important; -webkit-text-fill-color:#F1F5F9 !important; }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color:#CBD5E1 !important; -webkit-text-fill-color:#CBD5E1 !important; }
    section[data-testid="stSidebar"] [data-baseweb="select"] > div,
    section[data-testid="stSidebar"] [data-baseweb="input"] > div,
    section[data-testid="stSidebar"] [data-baseweb="base-input"] > div { background:#fff !important; border:1px solid #c7d7ea !important; border-radius:12px !important; }
    section[data-testid="stSidebar"] [data-baseweb="select"] *,
    section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] textarea { color:#1E293B !important; -webkit-text-fill-color:#1E293B !important; }
    section[data-testid="stSidebar"] [data-baseweb="tag"] { background:#dbeafe !important; }
    section[data-testid="stSidebar"] [data-baseweb="tag"] span { color:#1E293B !important; -webkit-text-fill-color:#1E293B !important; }
    section[data-testid="stSidebar"] svg { fill:#E2E8F0 !important; color:#E2E8F0 !important; }
    section[data-testid="stSidebar"] [data-baseweb="select"] svg,
    section[data-testid="stSidebar"] [data-baseweb="input"] svg,
    section[data-testid="stSidebar"] [data-baseweb="base-input"] svg { fill:#475569 !important; color:#475569 !important; }
    div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] { background:#fff !important; }
    li[role="option"], li[role="option"] * { color:#1E293B !important; background:#fff !important; -webkit-text-fill-color:#1E293B !important; }

    [data-testid="stMetric"] {
        min-height: 120px; background: linear-gradient(180deg, #1a2740 0%, #152238 100%); padding: 1rem 1.1rem; border-radius: 18px;
        border: 1px solid #2a3f5f; box-shadow: 0 10px 28px rgba(0,0,0,0.22);
    }
    [data-testid="stMetricLabel"] p { color:#B6C7DA !important; font-weight:600 !important; }
    [data-testid="stMetricValue"] { color:#F8FAFC !important; font-weight:800 !important; }
    [data-testid="stPlotlyChart"] {
        background: #152238; border: 1px solid #2a3f5f; border-radius: 18px; padding: 0.6rem;
        box-shadow: 0 10px 28px rgba(0,0,0,0.2);
    }
    [data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid #2a3f5f; background:#152238; }
    .stDownloadButton button, .stButton button {
        border-radius: 12px !important; border: 1px solid #3a5a7f !important; font-weight: 600 !important;
        background: #1a2f4a !important; color: #F1F5F9 !important; min-height: 44px;
    }
    .stDownloadButton button:hover, .stButton button:hover { border-color:#60a5fa !important; color:#fff !important; background:#23405f !important; }
    h1,h2,h3,h4 { color: #F1F5F9 !important; font-weight: 800 !important; letter-spacing: -0.02em; }
    p, li, label, span, div { color: #E5EEF7; }
    .stCaption, [data-testid="stCaptionContainer"] * { color:#B6C7DA !important; }
    .stMarkdown, [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { color:#E5EEF7 !important; }
    .stTextInput input, .stNumberInput input, .stDateInput input, .stTextArea textarea {
        background:#13243a !important; color:#F1F5F9 !important; -webkit-text-fill-color:#F1F5F9 !important;
        border:1px solid #35506f !important; border-radius:10px !important;
    }
    [data-baseweb="select"] > div { background:#13243a !important; border-color:#35506f !important; }
    [data-baseweb="select"] * { color:#F1F5F9 !important; -webkit-text-fill-color:#F1F5F9 !important; }
    details { background:#152238; border:1px solid #2a3f5f; border-radius:14px; padding:0.2rem 0.5rem; }
    details summary, details summary * { color:#F1F5F9 !important; }
    @media (max-width: 900px) { .hero { padding: 1.3rem 1.1rem; } .hero h1 { font-size: 1.6rem; } }
    </style>
    <div class="hero">
      <div class="hero-badge">AI-Powered Data Analysis</div>
      <h1>Upload & Analyze</h1>
      <p>Upload any CSV for automatic EDA, charts, insights, and AI-powered Q&A. Columns are detected automatically.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers: data loading & type detection
# ---------------------------------------------------------------------------

def load_csv(uploaded_file) -> pd.DataFrame | None:
    """Read an uploaded CSV safely and return a DataFrame or None on error."""
    if uploaded_file is None:
        return None

    try:
        raw_bytes = uploaded_file.getvalue()
        if not raw_bytes or len(raw_bytes.strip()) == 0:
            st.error("The uploaded file is empty. Please upload a CSV with data.")
            return None

        # Try common encodings; fall back to utf-8 with replacement.
        df = None
        last_error = None
        for enc in ("utf-8", "utf-8-sig", "latin1", "cp1252"):
            try:
                df = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc

        if df is None:
            st.error(f"Could not read the CSV file. Details: {last_error}")
            return None

        if df.empty:
            st.error("The CSV was read but contains no rows. Please upload a file with data.")
            return None

        # Drop completely empty columns created by trailing commas.
        df = df.dropna(axis=1, how="all")
        if df.shape[1] == 0:
            st.error("The CSV has no usable columns.")
            return None

        return df
    except pd.errors.EmptyDataError:
        st.error("The file is empty or not a valid CSV.")
        return None
    except pd.errors.ParserError as exc:
        st.error(f"CSV parsing error: {exc}")
        return None
    except Exception as exc:  # noqa: BLE001
        st.error(f"Invalid file: {exc}")
        return None


def detect_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """Detect numeric, categorical, and date columns automatically."""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    date_cols: list[str] = []

    for col in df.columns:
        series = df[col].dropna()
        if series.empty:
            categorical_cols.append(col)
            continue

        # Date detection: try parsing object/string columns that look like dates.
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            date_cols.append(col)
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            # Treat low-cardinality numeric columns as categorical if they look like IDs/codes? No - keep numeric.
            numeric_cols.append(col)
            continue

        # Try to parse as date for object columns.
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            sample = series.astype(str).head(50)
            # Heuristic: avoid converting plain numbers/categories.
            date_like = sample.str.match(r"^\d{1,4}[-/]\d{1,2}[-/]\d{1,4}").mean()
            if date_like > 0.6:
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().mean() > 0.6:
                    date_cols.append(col)
                    continue
            categorical_cols.append(col)
            continue

        categorical_cols.append(col)

    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "date": date_cols,
    }


def coerce_dates(df: pd.DataFrame, date_cols: list[str]) -> pd.DataFrame:
    """Return a copy with detected date columns parsed."""
    out = df.copy()
    for col in date_cols:
        if not pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = pd.to_datetime(out[col], errors="coerce")
    return out


def style_fig(fig):
    """Apply consistent premium styling to Plotly figures."""
    try:
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#13243a",
            font={"family": "Inter", "color": "#D7E5F3"},
            title_font={"size": 18, "color": "#F1F5F9", "family": "Inter"},
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1, "font": {"color": "#D7E5F3"}},
            hoverlabel={"bgcolor": "#1a2f4a", "font_size": 12, "font_family": "Inter", "font_color": "#F1F5F9"},
            margin=dict(l=50, r=30, t=70, b=60),
            colorway=["#60a5fa", "#2dd4bf", "#fbbf24", "#a78bfa", "#f87171", "#34d399"],
        )
        fig.update_xaxes(gridcolor="#2a3f5f", linecolor="#3a5270", automargin=True, tickfont={"color": "#C8D8EA"}, title_font={"color": "#D7E5F3"})
        fig.update_yaxes(gridcolor="#2a3f5f", linecolor="#3a5270", automargin=True, tickfont={"color": "#C8D8EA"}, title_font={"color": "#D7E5F3"})
    except Exception:
        pass
    return fig


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean missing values and duplicates with transparent reporting."""
    report: dict[str, Any] = {}
    cleaned = df.copy()

    rows_before = len(cleaned)
    dup_count = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates()
    report["duplicates_removed"] = dup_count

    missing_before = int(cleaned.isna().sum().sum())
    report["missing_before"] = missing_before

    # Fill numeric with median, categorical/date with mode or "Unknown".
    for col in cleaned.columns:
        if pd.api.types.is_numeric_dtype(cleaned[col]):
            if cleaned[col].isna().any():
                median_val = cleaned[col].median()
                cleaned[col] = cleaned[col].fillna(median_val)
        elif pd.api.types.is_datetime64_any_dtype(cleaned[col]):
            # Leave NaT as-is; dropping would lose rows. Keep transparent.
            pass
        else:
            if cleaned[col].isna().any():
                mode = cleaned[col].mode(dropna=True)
                fill_val = mode.iloc[0] if not mode.empty else "Unknown"
                cleaned[col] = cleaned[col].fillna(fill_val)

    report["missing_after"] = int(cleaned.isna().sum().sum())
    report["rows_before"] = rows_before
    report["rows_after"] = len(cleaned)
    return cleaned, report


# ---------------------------------------------------------------------------
# Insights
# ---------------------------------------------------------------------------

def generate_auto_insights(df: pd.DataFrame, types: dict[str, list[str]]) -> list[str]:
    """Generate 5 plain-English insights from any dataframe."""
    insights: list[str] = []
    numeric = types["numeric"]
    categorical = types["categorical"]
    date_cols = types["date"]

    # 1. Dataset size
    insights.append(
        f"The dataset has **{len(df):,} rows** and **{df.shape[1]:,} columns**, "
        f"with {len(numeric)} numeric, {len(categorical)} categorical, and {len(date_cols)} date column(s) detected."
    )

    # 2. Missing values
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if not missing.empty:
        top_miss_col = missing.index[0]
        pct = missing.iloc[0] / len(df) * 100
        insights.append(
            f"**Most missing values:** `{top_miss_col}` has {int(missing.iloc[0]):,} missing values "
            f"({pct:.1f}% of rows). {len(missing)} column(s) have missing data."
        )
    else:
        insights.append("**No missing values** were found in any column.")

    # 3. Highest category
    if categorical:
        cat_col = categorical[0]
        # pick the categorical column with most variation but not too many unique values
        for c in categorical:
            nunique = df[c].nunique(dropna=True)
            if 1 < nunique <= 50:
                cat_col = c
                break
        top_val = df[cat_col].value_counts(dropna=True).head(1)
        if not top_val.empty:
            name = top_val.index[0]
            count = int(top_val.iloc[0])
            insights.append(
                f"**Top category:** In `{cat_col}`, the most frequent value is `{name}` "
                f"with {count:,} rows ({count / len(df) * 100:.1f}%)."
            )

    # 4. Strongest correlation
    if len(numeric) >= 2:
        corr = df[numeric].corr(numeric_only=True).abs()
        corr_vals = corr.to_numpy().copy()
        np.fill_diagonal(corr_vals, 0)
        corr = pd.DataFrame(corr_vals, index=corr.index, columns=corr.columns)
        max_corr = corr.max().max()
        if pd.notna(max_corr) and max_corr > 0:
            pair = np.unravel_index(corr.values.argmax(), corr.shape)
            c1, c2 = corr.index[pair[0]], corr.columns[pair[1]]
            raw_corr = df[[c1, c2]].corr(numeric_only=True).iloc[0, 1]
            direction = "positive" if raw_corr >= 0 else "negative"
            insights.append(
                f"**Strongest correlation:** `{c1}` and `{c2}` have a {direction} correlation of "
                f"{raw_corr:.2f}. Correlation shows association, not causation."
            )
        else:
            insights.append("**Correlation:** No strong numeric correlation was detected.")
    else:
        insights.append("**Correlation:** Not enough numeric columns to calculate correlations.")

    # 5. Numeric outlier/spread or date range
    if numeric:
        spread_col = max(numeric, key=lambda c: df[c].std(skipna=True) if pd.notna(df[c].std(skipna=True)) else -1)
        std_val = df[spread_col].std(skipna=True)
        mean_val = df[spread_col].mean(skipna=True)
        insights.append(
            f"**Highest spread:** `{spread_col}` has mean {mean_val:,.2f} and standard deviation {std_val:,.2f}, "
            f"indicating {'high' if std_val > abs(mean_val) else 'moderate'} variability."
        )
    elif date_cols:
        dcol = date_cols[0]
        parsed = pd.to_datetime(df[dcol], errors="coerce")
        insights.append(
            f"**Date range:** `{dcol}` spans from {parsed.min()} to {parsed.max()}."
        )
    else:
        insights.append("**Spread:** No numeric columns available for spread analysis.")

    # Ensure exactly 5 insights
    while len(insights) < 5:
        insights.append("No additional insight available for this dataset.")
    return insights[:5]


# ---------------------------------------------------------------------------
# LLM Q&A
# ---------------------------------------------------------------------------

DANGEROUS_PATTERNS = [
    r"\bimport\b", r"\bexec\b", r"\beval\b", r"\bopen\b", r"\bos\b", r"\bsys\b",
    r"\bsubprocess\b", r"\bshutil\b", r"\bpathlib\b", r"\brequests\b", r"\bsocket\b",
    r"\bhttp\b", r"\burllib\b", r"\bpickle\b", r"\bjoblib\b", r"\b__\w+__\b",
    r"\bglobals\b", r"\blocals\b", r"\bcompile\b", r"\bgetattr\b", r"\bsetattr\b",
    r"\bdelattr\b", r"\binput\b", r"\bbreakpoint\b", r"\bexit\b", r"\bquit\b",
]


def is_code_safe(code: str) -> tuple[bool, str]:
    """Basic safety checks before executing LLM-generated pandas code."""
    lowered = code.lower()
    for pattern in DANGEROUS_PATTERNS:
        if re.search(pattern, lowered):
            return False, f"Blocked unsafe pattern: `{pattern}`"
    if len(code) > 4000:
        return False, "Generated code is too long."
    return True, "ok"


def ask_llm(question: str, df: pd.DataFrame, types: dict[str, list[str]]) -> dict[str, Any]:
    """Ask the configured LLM to generate pandas code for a question."""
    import os

    def _secret(name: str, default: str = "") -> str:
        # Prefer Streamlit secrets (local/.streamlit/secrets.toml or Cloud secrets),
        # then fall back to environment variables (Render/Railway/etc.).
        try:
            val = st.secrets.get(name, "")
        except Exception:
            val = ""
        if not val:
            val = os.getenv(name, default)
        return str(val).strip()

    provider = _secret("LLM_PROVIDER", "gemini").lower()
    api_key = _secret("LLM_API_KEY", "")
    model = _secret("LLM_MODEL", "")

    if not api_key:
        return {"error": "No API key found. Add `LLM_API_KEY` to `.streamlit/secrets.toml` (local) or as an environment variable (Render)."}

    # Build a compact schema description (no raw data sent beyond schema/sample stats).
    schema_lines = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        nunique = df[col].nunique(dropna=True)
        sample_vals = df[col].dropna().unique()[:3].tolist()
        schema_lines.append(f"- {col} ({dtype}, unique={nunique}, samples={sample_vals})")
    schema = "\n".join(schema_lines[:60])

    prompt = f"""You are a data analyst assistant. The user has a pandas DataFrame named `df`.
Columns and types:
{schema}

Detected numeric columns: {types['numeric'][:30]}
Detected categorical columns: {types['categorical'][:30]}
Detected date columns: {types['date'][:30]}
Rows: {len(df)}, Columns: {df.shape[1]}

User question: {question}

Return ONLY Python code (no markdown fences, no explanation). The code must:
- Use only `df`, `pd`, `np`, and `px` (plotly.express) which are already available.
- Assign the final answer to a variable named `result`.
- `result` can be a pandas DataFrame, Series, scalar, string, or a plotly Figure.
- Do not import anything. Do not read/write files. Do not use network, os, sys, exec, eval, open.
- If making a chart, assign the plotly figure to `result`.
- Keep it simple and robust.
"""

    try:
        if provider == "openai":
            return _ask_openai(api_key, model or "gpt-4o-mini", prompt)
        if provider == "claude":
            return _ask_claude(api_key, model or "claude-3-5-sonnet-latest", prompt)
        return _ask_gemini(api_key, model or "gemini-2.0-flash", prompt)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"LLM request failed: {exc}"}


def _ask_gemini(api_key: str, model: str, prompt: str) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    resp = requests.post(
        url,
        params={"key": api_key},
        json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.1}},
        timeout=60,
    )
    if resp.status_code != 200:
        return {"error": f"Gemini API error {resp.status_code}: {resp.text[:500]}"}
    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return {"code": _strip_code_fences(text)}


def _ask_openai(api_key: str, model: str, prompt: str) -> dict[str, Any]:
    url = "https://api.openai.com/v1/chat/completions"
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1},
        timeout=60,
    )
    if resp.status_code != 200:
        return {"error": f"OpenAI API error {resp.status_code}: {resp.text[:500]}"}
    data = resp.json()
    text = data["choices"][0]["message"]["content"]
    return {"code": _strip_code_fences(text)}


def _ask_claude(api_key: str, model: str, prompt: str) -> dict[str, Any]:
    url = "https://api.anthropic.com/v1/messages"
    resp = requests.post(
        url,
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={"model": model, "max_tokens": 1024, "messages": [{"role": "user", "content": prompt}]},
        timeout=60,
    )
    if resp.status_code != 200:
        return {"error": f"Claude API error {resp.status_code}: {resp.text[:500]}"}
    data = resp.json()
    text = data["content"][0]["text"]
    return {"code": _strip_code_fences(text)}


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:python)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def run_generated_code(code: str, df: pd.DataFrame) -> dict[str, Any]:
    """Execute generated pandas code in a restricted local namespace."""
    safe, reason = is_code_safe(code)
    if not safe:
        return {"error": f"Unsafe code blocked: {reason}", "code": code}

    local_ns: dict[str, Any] = {"df": df.copy(), "pd": pd, "np": np, "px": px}
    global_ns: dict[str, Any] = {"__builtins__": {
        "len": len, "range": range, "min": min, "max": max, "sum": sum, "abs": abs,
        "round": round, "sorted": sorted, "list": list, "dict": dict, "set": set,
        "tuple": tuple, "str": str, "int": int, "float": float, "bool": bool,
        "print": print, "enumerate": enumerate, "zip": zip, "map": map, "filter": filter,
        "any": any, "all": all, "isinstance": isinstance, "True": True, "False": False, "None": None,
    }}
    try:
        exec(code, global_ns, local_ns)  # noqa: S102 - restricted namespace, guarded by is_code_safe
        result = local_ns.get("result", None)
        return {"result": result, "code": code}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"Error running generated code: {exc}", "traceback": traceback.format_exc(), "code": code}


def explain_result(question: str, result: Any) -> str:
    """Generate a short plain-English explanation for the result."""
    if isinstance(result, pd.DataFrame):
        return f"Found a table with {len(result):,} row(s) and {result.shape[1]:,} column(s) for: '{question}'."
    if isinstance(result, pd.Series):
        return f"Found a series with {len(result):,} value(s) for: '{question}'."
    if hasattr(result, "to_dict") and hasattr(result, "update_layout"):
        return f"Created a chart to answer: '{question}'."
    return f"Answer for '{question}': {result}"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV file to start automatic EDA. The analysis adapts to any column names.")
    st.stop()

df_raw = load_csv(uploaded)
if df_raw is None:
    st.stop()

# Store working dataframe in session state per uploaded file name.
file_key = f"upload::{uploaded.name}::{uploaded.size}"
if st.session_state.get("file_key") != file_key:
    st.session_state["file_key"] = file_key
    st.session_state["df_working"] = df_raw.copy()
    st.session_state["clean_report"] = None

df = st.session_state["df_working"]
types = detect_column_types(df)
df_typed = coerce_dates(df, types["date"])

# ---- Preview & overview ----
st.subheader("1. Data preview & overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{df.shape[0]:,}")
c2.metric("Columns", f"{df.shape[1]:,}")
c3.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
c4.metric("Total missing values", f"{int(df.isna().sum().sum()):,}")

st.dataframe(df.head(50), width="stretch")

with st.expander("Data types"):
    dtype_df = pd.DataFrame({
        "Column": df.columns,
        "Type": [str(df[c].dtype) for c in df.columns],
        "Detected as": [
            "date" if c in types["date"] else "numeric" if c in types["numeric"] else "categorical"
            for c in df.columns
        ],
        "Non-null": [int(df[c].notna().sum()) for c in df.columns],
        "Unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    st.dataframe(dtype_df, width="stretch")

# ---- Missing values & duplicates ----
st.subheader("2. Missing values & duplicates")
missing_table = pd.DataFrame({
    "Column": df.columns,
    "Missing values": [int(df[c].isna().sum()) for c in df.columns],
    "Missing %": [round(df[c].isna().mean() * 100, 2) for c in df.columns],
}).sort_values("Missing values", ascending=False)
st.dataframe(missing_table, width="stretch")

dup_count = int(df.duplicated().sum())
st.write(f"**Duplicate rows:** {dup_count:,}")

if st.button("Clean missing values & duplicates", type="primary"):
    cleaned_df, report = clean_dataframe(df)
    st.session_state["df_working"] = cleaned_df
    st.session_state["clean_report"] = report
    st.success(
        f"Cleaned: removed {report['duplicates_removed']:,} duplicate row(s), "
        f"filled {report['missing_before'] - report['missing_after']:,} missing value(s). "
        f"Rows: {report['rows_before']:,} -> {report['rows_after']:,}."
    )
    st.rerun()

if st.session_state.get("clean_report"):
    st.caption(f"Last clean report: {st.session_state['clean_report']}")

# ---- Summary statistics ----
st.subheader("3. Summary statistics")
if types["numeric"]:
    st.markdown("**Numeric columns**")
    st.dataframe(df[types["numeric"]].describe().T, width="stretch")
else:
    st.info("No numeric columns detected.")

if types["categorical"]:
    st.markdown("**Categorical columns**")
    cat_summary = pd.DataFrame({
        "Column": types["categorical"],
        "Unique": [df[c].nunique(dropna=True) for c in types["categorical"]],
        "Top value": [df[c].mode(dropna=True).iloc[0] if not df[c].mode(dropna=True).empty else "" for c in types["categorical"]],
        "Top freq": [int(df[c].value_counts(dropna=True).iloc[0]) if not df[c].value_counts(dropna=True).empty else 0 for c in types["categorical"]],
    })
    st.dataframe(cat_summary, width="stretch")
else:
    st.info("No categorical columns detected.")

# ---- Auto charts ----
st.subheader("4. Automatic charts")
left, right = st.columns(2)

with left:
    st.markdown("**Histograms (numeric columns)**")
    if types["numeric"]:
        num_col = st.selectbox("Numeric column for histogram", types["numeric"], key="hist_col")
        fig = px.histogram(df_typed, x=num_col, nbins=30, title=f"Distribution of {num_col}")
        st.plotly_chart(style_fig(fig), width="stretch")
    else:
        st.info("No numeric columns for histograms.")

with right:
    st.markdown("**Top categories (bar chart)**")
    if types["categorical"]:
        cat_col = st.selectbox("Categorical column for bar chart", types["categorical"], key="bar_col")
        top_n = st.slider("Top N categories", 5, 30, 10, key="bar_n")
        counts = df_typed[cat_col].astype(str).value_counts().head(top_n).reset_index()
        counts.columns = [cat_col, "Count"]
        fig = px.bar(counts, x=cat_col, y="Count", title=f"Top {top_n} values in {cat_col}")
        st.plotly_chart(style_fig(fig), width="stretch")
    else:
        st.info("No categorical columns for bar charts.")

st.markdown("**Correlation heatmap**")
if len(types["numeric"]) >= 2:
    corr = df_typed[types["numeric"]].corr(numeric_only=True)
    fig = px.imshow(corr, text_auto=".2f", aspect="auto", title="Correlation heatmap (numeric columns)")
    st.plotly_chart(style_fig(fig), width="stretch")
else:
    st.info("Need at least 2 numeric columns for a correlation heatmap.")

st.markdown("**Time trend**")
if types["date"]:
    dcol = st.selectbox("Date column", types["date"], key="trend_date")
    numeric_for_trend = types["numeric"]
    if numeric_for_trend:
        ycol = st.selectbox("Numeric column to trend", numeric_for_trend, key="trend_y")
        trend_df = df_typed[[dcol, ycol]].dropna().copy()
        trend_df[dcol] = pd.to_datetime(trend_df[dcol], errors="coerce")
        trend_df = trend_df.dropna().sort_values(dcol)
        trend_df["Period"] = trend_df[dcol].dt.to_period("M").astype(str)
        agg = trend_df.groupby("Period", as_index=False)[ycol].sum()
        fig = px.line(agg, x="Period", y=ycol, markers=True, title=f"{ycol} trend over time ({dcol})")
        st.plotly_chart(style_fig(fig), width="stretch")
    else:
        st.info("A date column exists, but no numeric column was found for a trend.")
else:
    st.info("No date column detected - time trend is unavailable.")

# ---- Custom chart ----
st.subheader("5. Custom chart builder")
all_cols = df.columns.tolist()
if all_cols:
    cc1, cc2, cc3 = st.columns(3)
    x_axis = cc1.selectbox("X axis", all_cols, key="custom_x")
    y_axis = cc2.selectbox("Y axis", [None] + all_cols, key="custom_y")
    chart_type = cc3.selectbox("Chart type", ["Bar", "Line", "Scatter", "Histogram", "Box"], key="custom_type")

    try:
        if chart_type == "Histogram":
            fig = px.histogram(df_typed, x=x_axis, title=f"Histogram of {x_axis}")
        elif chart_type == "Bar":
            if y_axis:
                fig = px.bar(df_typed, x=x_axis, y=y_axis, title=f"{y_axis} by {x_axis}")
            else:
                vc = df_typed[x_axis].astype(str).value_counts().reset_index().head(30)
                vc.columns = [x_axis, "Count"]
                fig = px.bar(vc, x=x_axis, y="Count", title=f"Count by {x_axis}")
        elif chart_type == "Line":
            if y_axis:
                fig = px.line(df_typed, x=x_axis, y=y_axis, title=f"{y_axis} over {x_axis}")
            else:
                st.warning("Pick a Y axis for a line chart.")
                fig = None
        elif chart_type == "Scatter":
            if y_axis:
                fig = px.scatter(df_typed, x=x_axis, y=y_axis, title=f"{y_axis} vs {x_axis}")
            else:
                st.warning("Pick a Y axis for a scatter chart.")
                fig = None
        else:  # Box
            if y_axis:
                fig = px.box(df_typed, x=x_axis, y=y_axis, title=f"{y_axis} by {x_axis}")
            else:
                fig = px.box(df_typed, y=x_axis, title=f"Box plot of {x_axis}")

        if fig is not None:
            st.plotly_chart(style_fig(fig), width="stretch")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not build chart: {exc}")

# ---- Auto insights ----
st.subheader("6. Auto-generated insights")
insights = generate_auto_insights(df_typed, types)
for i, insight in enumerate(insights, start=1):
    st.markdown(f"{i}. {insight}")

# ---- Q&A ----
st.subheader("7. Ask Questions (Q&A)")
st.caption(
    "Ask a question in plain English. The app uses the configured LLM API to generate pandas code, "
    "runs it safely, and shows the result. API key is read from secrets/environment variables (never hardcoded)."
)

question = st.text_input("Your question", placeholder="e.g. Which category has the highest sales?")
ask_btn = st.button("Ask", type="secondary")

if ask_btn and question.strip():
    with st.spinner("Generating answer..."):
        llm_response = ask_llm(question.strip(), df_typed, types)

    if "error" in llm_response:
        st.error(llm_response["error"])
    else:
        code = llm_response.get("code", "")
        run_out = run_generated_code(code, df_typed)

        with st.expander("Generated pandas code", expanded=False):
            st.code(run_out.get("code", code), language="python")

        if "error" in run_out:
            st.error(run_out["error"])
            if run_out.get("traceback"):
                with st.expander("Traceback"):
                    st.code(run_out["traceback"])
        else:
            result = run_out.get("result")
            st.markdown("**Answer**")
            st.write(explain_result(question, result))
            if isinstance(result, pd.DataFrame):
                st.dataframe(result, width="stretch")
            elif isinstance(result, pd.Series):
                st.dataframe(result.reset_index(), width="stretch")
            elif hasattr(result, "to_dict") and hasattr(result, "update_layout"):
                st.plotly_chart(style_fig(result), width="stretch")
            else:
                st.write(result)

# ---- Downloads ----
st.subheader("8. Downloads")
dl1, dl2 = st.columns(2)

clean_csv = df.to_csv(index=False).encode("utf-8")
dl1.download_button(
    "Download cleaned/current CSV",
    data=clean_csv,
    file_name="cleaned_data.csv",
    mime="text/csv",
)

# Summary report
report_lines = [
    "# Auto EDA Summary Report",
    "",
    f"- File: {uploaded.name}",
    f"- Rows: {df.shape[0]:,}",
    f"- Columns: {df.shape[1]:,}",
    f"- Duplicate rows: {int(df.duplicated().sum()):,}",
    f"- Total missing values: {int(df.isna().sum().sum()):,}",
    f"- Numeric columns: {', '.join(types['numeric']) or 'None'}",
    f"- Categorical columns: {', '.join(types['categorical']) or 'None'}",
    f"- Date columns: {', '.join(types['date']) or 'None'}",
    "",
    "## Missing values",
]
for _, row in missing_table.iterrows():
    report_lines.append(f"- {row['Column']}: {int(row['Missing values'])} ({row['Missing %']}%)")
report_lines.append("")
report_lines.append("## Auto insights")
for i, ins in enumerate(insights, start=1):
    clean_ins = ins.replace("**", "").replace("`", "")
    report_lines.append(f"{i}. {clean_ins}")

report_text = "\n".join(report_lines).encode("utf-8")
dl2.download_button(
    "Download summary report (Markdown)",
    data=report_text,
    file_name="eda_summary_report.md",
    mime="text/markdown",
)
