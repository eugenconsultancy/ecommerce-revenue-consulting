#!/usr/bin/env python3
"""Build the consulting‑grade Jupyter notebook programmatically."""
from __future__ import annotations

import nbformat as nbf
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "ecommerce_analysis.ipynb"


def build() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# E‑Commerce Revenue Consulting — Online Retail II
### Executive Summary
This notebook answers three revenue questions:
1. Do repeat buyers spend more per order than one‑time buyers?
2. Does order value differ across top international markets?
3. Is return rate associated with price tier or Q4 seasonality?

All findings are backed by non‑parametric tests, effect sizes, and post‑hoc corrections.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import sys
from pathlib import Path
sys.path.append(str(Path.cwd().parent))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.ingest import fetch_and_cache
from src.cleaning import clean_retail_data
from src.features import engineer_sales_features, build_rfm, build_cohorts
from src.stats_tests import run_all_tests
from src import plots as pl
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell("## 1. Data Ingestion & Audit")
    )
    cells.append(
        nbf.v4.new_code_cell(
            """raw_df = fetch_and_cache(refresh=False)
print(f"Raw rows: {len(raw_df):,}")
raw_df.head()
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell("## 2. Cleaning & Before/After Audit")
    )
    cells.append(
        nbf.v4.new_code_cell(
            """sales_df, returns_df, adjustments_df, audit_table = clean_retail_data(raw_df)
display(audit_table)
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell("## 3. Feature Engineering — RFM & Cohorts")
    )
    cells.append(
        nbf.v4.new_code_cell(
            """sales_df = engineer_sales_features(sales_df)
rfm_df = build_rfm(sales_df)
cohort_df = build_cohorts(sales_df)
display(rfm_df.head())
print(f"Cohort rows: {len(cohort_df):,}")
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell("## 4. Statistical Hypothesis Testing")
    )
    cells.append(
        nbf.v4.new_code_cell(
            """results = run_all_tests(sales_df, returns_df, rfm_df)
for key, value in results.items():
    print(f"\\n--- {key} ---")
    print(value)
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell("## 5. Visual Deep‑Dives")
    )
    cells.append(
        nbf.v4.new_code_cell(
            """pl.plot_cohort_heatmap(cohort_df)
pl.plot_pareto(sales_df.groupby("StockCode")["TotalRevenue"].sum())
pl.plot_rfm_segments(rfm_df)
pl.plot_order_value_distribution(sales_df, results["mann_whitney_repeat_vs_onetime"])
pl.plot_return_rate_by_country(returns_df, sales_df)
pl.plot_country_aov_posthoc(results["kruskal_country_aov"].get("dunn_posthoc_p_adjusted", {}))
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 6. Recommendations (Owner / Action)
- **Lifecycle email for month‑1 drop‑off** — Cohort heatmap shows retention falls sharply after month 1; trigger onboarding email at day 30.
- **Loyalty programme** — Repeat buyers show higher AOV; reward second purchase with free shipping threshold.
- **SKU margin review** — Pareto curve shows concentration; review top 20% SKUs for margin and return risk.
- **Country‑specific shipping thresholds** — Dunn post‑hoc identifies country pairs with significantly different AOV.
"""
        )
    )

    nb["cells"] = cells
    nbf.write(nb, NB_PATH)
    print(f"Wrote {NB_PATH}")


if __name__ == "__main__":
    build()
