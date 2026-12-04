"""
Rebuild notebooks/01_retail_sales_eda.ipynb from src/retail_pipeline.py.

Why this exists
---------------
The notebook and the command-line script must never drift apart. Markers of the
form `# %% CELL: Name` split the pipeline into notebook cells. This script wraps
those code cells with teaching markdown and writes a standard .ipynb file.

Run after editing the pipeline:
    python scripts/build_notebook.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
SOURCE_FILE = BASE_DIR / "src" / "retail_pipeline.py"
NOTEBOOK_PATH = BASE_DIR / "notebooks" / "01_retail_sales_eda.ipynb"

MARKER = re.compile(r"^# %% CELL:\s*(.+?)\s*$")

MARKDOWN = {
    "Imports and project paths": (
        "# Retail Sales EDA and Insights Dashboard (EDA)\n\n"
        "**Author:** [arshxaryan](https://github.com/arshxaryan)\n\n"
        "This notebook is the learning and presentation version of the project. "
        "Every cell is written in beginner-friendly language and explains *why* "
        "the step matters, not just *what* the code does.\n\n"
        "### Stage 1 — Project setup\n\n"
        "**Problem statement.** Retail managers often celebrate sales growth while "
        "missing that some sales lose money after discounts. This project turns a "
        "raw Superstore-style order file into trusted numbers, charts and clear "
        "actions.\n\n"
        "**Objectives.** (1) verify data quality, (2) describe sales and profit "
        "patterns, (3) find the levers behind profit, and (4) present the result "
        "in a filterable dashboard.\n\n"
        "**Five to seven business questions.**\n"
        "1. How many orders did we process, and what were total sales and profit?\n"
        "2. Which categories, sub-categories and products earn the most and least?\n"
        "3. Which regions and customer segments drive performance?\n"
        "4. Do deeper discounts reduce profit margin?\n"
        "5. Is there monthly or yearly seasonality we can plan for?\n"
        "6. Are repeat customers more valuable than one-time buyers?\n"
        "7. Can we measure delivery time from the available dates?\n\n"
        "The cell below imports libraries and fixes project paths relative to this "
        "notebook, so the code works on any computer."
    ),
    "Small display helpers": (
        "Small helpers keep later cells readable. `section()` prints headers, and "
        "`fmt_number()` / `fmt_percent()` format output without assuming a currency "
        "that the CSV never declared."
    ),
    "Stage 1 - file discovery": (
        "### Put your CSV in `data/raw/`\n\n"
        "`find_data_file()` looks for an explicit path, then the `RETAIL_CSV` "
        "environment variable, then the newest CSV in `data/raw/`. If nothing is "
        "found, it raises a clear error instead of analysing a random file."
    ),
    "Stage 1 - column normalisation": (
        "Real exports contain small spelling differences (`OrderDate`, `Sub Category`). "
        "We standardise those names **once** so every later function can use the "
        "same schema. Required columns are checked immediately; optional columns "
        "are never assumed."
    ),
    "Stage 2 - load and understand the data": (
        "### Stage 2 — Data understanding\n\n"
        "Before cleaning, we inspect five things: **shape**, **dtypes**, **head**, "
        "**describe()**, and **unique / missing counts**. This is like a doctor's "
        "check-up: it tells us which columns are numeric, which dates arrived as "
        "text, and where blanks are hiding."
    ),
    "Stage 3 - date parsing helper": (
        "### Stage 3 — Data cleaning and preprocessing\n\n"
        "Dates frequently arrive as text. `errors='coerce'` converts impossible "
        "values to `NaT` rather than crashing the notebook. We only try a "
        "day-first parse when the first attempt clearly failed — that avoids "
        "silently swapping 03/04/2024."
    ),
    "Stage 3 - IQR outlier capping": (
        "#### Outliers with the IQR rule\n\n"
        "A value more than `1.5 × IQR` beyond a quartile is unusual. We **flag** it "
        "and **cap** it instead of deleting the row: one extreme order should not "
        "disappear from the business story, but it also should not dominate every "
        "average. Discount is intentionally not capped because a high discount is "
        "a real decision, not a data-entry error."
    ),
    "Stage 3 - feature engineering": (
        "#### Feature engineering\n\n"
        "Raw columns answer basic questions; engineered columns answer business "
        "questions. `Year`, `Month`, `Quarter` and `Day of Week` unlock trends. "
        "`Profit Margin` compares profitability across differently sized orders. "
        "`Delivery Days` is calculated **only** when a genuine Ship Date exists."
    ),
    "Stage 3 - orchestrate cleaning": (
        "Now we run the full cleaning sequence: text clean-up, exact duplicates, "
        "numeric coercion, discount scale, critical missing values, categorical "
        "placeholders, dates, IQR capping, and feature engineering. Each choice is "
        "printed so a reviewer can audit it."
    ),
    "Stage 3 - save the clean file": (
        "Saving a cleaned CSV means the Streamlit dashboard does not repeat the "
        "cleaning logic on every page refresh. It also gives you a single trusted "
        "file to attach to the college submission."
    ),
    "Stage 4 - KPI and aggregation helpers": (
        "### Stage 4 — Exploratory data analysis\n\n"
        "These helpers are the building blocks of EDA. `build_summary()` computes "
        "the five dashboard KPIs. `group_summary()` answers 'by category / region "
        "/ segment?' questions with one function. The trend and customer helpers "
        "answer the time and loyalty questions."
    ),
    "Stage 4 - print the EDA tables": (
        "Run the helpers and read the tables carefully. In EDA, the table is the "
        "evidence; the chart is how we communicate that evidence."
    ),
    "Stage 5 - visualisations": (
        "### Stage 5 — Visualizations\n\n"
        "The project creates **17 charts**, exceeding the required 12: histograms, "
        "bar charts, a pie chart, box plots, scatter plots, a heatmap, a dual-axis "
        "line chart, a stacked bar and a Plotly treemap. Every chart carries a "
        "title, labelled axes (or clear slice labels for pie/treemap) and a "
        "one-line insight."
    ),
    "Stage 6 - data-backed insights": (
        "### Stage 6 — Insights and recommendations\n\n"
        "An insight is not just a number. Each item below pairs **evidence** "
        "calculated from the cleaned data with an **action** a manager could take. "
        "Change the CSV and these sentences update automatically."
    ),
    "Stage 8 - run everything": (
        "### Stage 8 — One-cell reproduction\n\n"
        "The helper below runs all stages. Use it for a quick re-run, or execute the "
        "cells above one at a time while learning."
    ),
}


def split_pipeline(source: str) -> Dict[str, str]:
    """Split the pipeline file into a title -> code mapping."""
    cells: Dict[str, str] = {}
    current_title: str | None = None
    current_lines: List[str] = []

    for line in source.splitlines(keepends=True):
        match = MARKER.match(line.rstrip("\r\n"))
        if match:
            if current_title:
                cells[current_title] = "".join(current_lines).strip() + "\n"
            current_title = match.group(1).strip()
            current_lines = []
        elif current_title:
            current_lines.append(line)

    if current_title:
        cells[current_title] = "".join(current_lines).strip() + "\n"

    return cells


def code_cell(source: str) -> Dict[str, Any]:
    """Create a nbformat-style code cell."""
    lines = source.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def markdown_cell(source: str) -> Dict[str, Any]:
    """Create a nbformat-style markdown cell."""
    lines = source.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def main() -> None:
    """Write the notebook from the pipeline source."""
    source = SOURCE_FILE.read_text(encoding="utf-8")
    cells = split_pipeline(source)

    missing = [name for name in MARKDOWN if name not in cells]
    if missing:
        raise RuntimeError(f"Markers missing from pipeline: {missing}")

    # Teaching order: insights are explained after charts.
    order = [
        "Imports and project paths",
        "Small display helpers",
        "Stage 1 - file discovery",
        "Stage 1 - column normalisation",
        "Stage 2 - load and understand the data",
        "Stage 3 - date parsing helper",
        "Stage 3 - IQR outlier capping",
        "Stage 3 - feature engineering",
        "Stage 3 - orchestrate cleaning",
        "Stage 3 - save the clean file",
        "Stage 4 - KPI and aggregation helpers",
        "Stage 4 - print the EDA tables",
        "Stage 5 - visualisations",
        "Stage 6 - data-backed insights",
        "Stage 8 - run everything",
    ]

    notebook_cells: List[Dict[str, Any]] = []
    for title in order:
        notebook_cells.append(markdown_cell(MARKDOWN[title]))
        code = cells[title]

        # In Jupyter, __name__ == '__main__'. Remove the CLI guard so the
        # notebook does not parse Jupyter's command-line arguments.
        code = code.replace(
            'if __name__ == "__main__":\n    main()\n', ""
        )
        notebook_cells.append(code_cell(code))

    notebook_cells.append(markdown_cell(
        "### Final cell — run the whole project\n\n"
        "`show_figures=True` displays figures inline. The same outputs are also "
        "saved under `outputs/` for your report and presentation."
    ))
    notebook_cells.append(code_cell(
        "results = run_full_analysis(show_figures=True)\n\n"
        "print('\\nReturned objects:', ', '.join(results.keys()))\n"
        "print('\\nClean data shape:', results['clean'].shape)\n"
    ))

    notebook = {
        "cells": notebook_cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
                "mimetype": "text/x-python",
                "codemirror_mode": {"name": "ipython", "version": 3},
                "pygments_lexer": "ipython3",
                "nbconvert_exporter": "python",
                "file_extension": ".py",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Notebook written to: {NOTEBOOK_PATH}")
    print(f"Cells: {len(notebook_cells)}")


if __name__ == "__main__":
    main()
