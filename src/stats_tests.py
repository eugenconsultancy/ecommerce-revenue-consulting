#!/usr/bin/env python3
"""
Statistical hypothesis testing suite with effect sizes and post-hoc corrections.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats
import scikit_posthocs as sp


def _safe_float(value: Any) -> Optional[float]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return float(value)


def _invoice_totals(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales to invoice-level totals for known customers."""
    known = sales_df.dropna(subset=["Customer ID"]).copy()
    if known.empty:
        return pd.DataFrame()
    return (
        known.groupby(["Customer ID", "Invoice"], as_index=False)["TotalRevenue"]
        .sum()
        .rename(columns={"TotalRevenue": "InvoiceTotal"})
    )


def mann_whitney_repeat_vs_onetime(sales_df: pd.DataFrame) -> Dict[str, Any]:
    """Mann-Whitney U test: repeat vs one-time buyer order values."""
    invoice_df = _invoice_totals(sales_df)
    if invoice_df.empty:
        return {"test": "Mann-Whitney U", "error": "empty_invoice_data"}

    counts = (
        invoice_df.groupby("Customer ID")["Invoice"].nunique().rename("n_invoices")
    )
    invoice_df = invoice_df.merge(counts, on="Customer ID", how="left")

    repeat = invoice_df.loc[invoice_df["n_invoices"] > 1, "InvoiceTotal"].dropna()
    onetime = invoice_df.loc[invoice_df["n_invoices"] == 1, "InvoiceTotal"].dropna()

    if len(repeat) < 2 or len(onetime) < 2:
        return {"test": "Mann-Whitney U", "error": "insufficient_group_size"}

    U, p = stats.mannwhitneyu(repeat, onetime, alternative="two-sided")
    n1, n2 = len(repeat), len(onetime)
    r = 2 * U / (n1 * n2) - 1  # rank-biserial correlation

    return {
        "test": "Mann-Whitney U",
        "group1": "repeat_buyers",
        "group2": "one_time_buyers",
        "n1": n1,
        "n2": n2,
        "median_repeat": float(repeat.median()),
        "median_onetime": float(onetime.median()),
        "U_stat": float(U),
        "p_value": float(p),
        "effect_size_rank_biserial": float(r),
        "significant": bool(p < 0.05),
    }


def kruskal_country_aov(sales_df: pd.DataFrame, top_n: int = 5) -> Dict[str, Any]:
    """Kruskal-Wallis across top countries by revenue + Dunn post-hoc."""
    known = sales_df.dropna(subset=["Customer ID", "Country"]).copy()
    if known.empty:
        return {"test": "Kruskal-Wallis", "error": "empty_data"}

    invoice_df = (
        known.groupby(["Country", "Invoice"], as_index=False)["TotalRevenue"]
        .sum()
        .rename(columns={"TotalRevenue": "InvoiceTotal"})
    )
    top_countries = (
        invoice_df.groupby("Country")["InvoiceTotal"]
        .sum()
        .nlargest(top_n)
        .index.tolist()
    )
    subset = invoice_df[invoice_df["Country"].isin(top_countries)]

    groups = [
        subset.loc[subset["Country"] == c, "InvoiceTotal"].dropna().values
        for c in top_countries
    ]
    groups = [g for g in groups if len(g) >= 2]
    if len(groups) < 2:
        return {"test": "Kruskal-Wallis", "error": "insufficient_groups"}

    H, p = stats.kruskal(*groups)
    dunn = sp.posthoc_dunn(
        subset, val_col="InvoiceTotal", group_col="Country", p_adjust="holm"
    )

    return {
        "test": "Kruskal-Wallis",
        "countries": top_countries,
        "H_stat": float(H),
        "p_value": float(p),
        "significant": bool(p < 0.05),
        "dunn_posthoc_p_adjusted": dunn.round(6).to_dict(),
    }


def chi_square_return_rate_price_tier(
    sales_df: pd.DataFrame, returns_df: pd.DataFrame
) -> Dict[str, Any]:
    """Chi-square: return rate vs price tier (median split)."""
    if sales_df.empty or returns_df.empty:
        return {"test": "Chi-Square", "error": "empty_data"}

    sales_inv = sales_df.groupby("Invoice", as_index=False).agg(
        avg_price=("Price", "mean")
    )
    returns_inv = returns_df.groupby("Invoice", as_index=False).agg(
        avg_price=("Price", "mean")
    )
    sales_inv["is_return"] = 0
    returns_inv["is_return"] = 1
    all_inv = pd.concat([sales_inv, returns_inv], ignore_index=True).dropna(
        subset=["avg_price"]
    )
    if all_inv.empty:
        return {"test": "Chi-Square", "error": "empty_combined"}

    median_price = all_inv["avg_price"].median()
    all_inv["price_tier"] = np.where(
        all_inv["avg_price"] > median_price, "High", "Low"
    )
    contingency = pd.crosstab(all_inv["price_tier"], all_inv["is_return"])

    chi2, p, dof, expected = stats.chi2_contingency(contingency)
    n = contingency.values.sum()
    min_dim = min(contingency.shape) - 1
    cramers_v = (
        float(np.sqrt(chi2 / (n * min_dim))) if n > 0 and min_dim > 0 else None
    )

    return {
        "test": "Chi-Square",
        "contingency_table": contingency.to_dict(),
        "chi2": float(chi2),
        "p_value": float(p),
        "dof": int(dof),
        "expected_min": float(expected.min()),
        "cramers_v": cramers_v,
        "significant": bool(p < 0.05),
    }


def chi_square_return_rate_q4(sales_df: pd.DataFrame, returns_df: pd.DataFrame) -> Dict[str, Any]:
    """Chi-square: return rate vs Q4 vs Q1-Q3."""
    if sales_df.empty or returns_df.empty:
        return {"test": "Chi-Square", "error": "empty_data"}

    def _quarter(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"], errors="coerce")
        out["quarter"] = out["InvoiceDate"].dt.quarter
        out["is_return"] = 1 if frame is returns_df else 0
        return out

    combined = pd.concat([_quarter(sales_df), _quarter(returns_df)], ignore_index=True)
    combined = combined.dropna(subset=["quarter"])
    if combined.empty:
        return {"test": "Chi-Square", "error": "empty_combined"}

    combined["season"] = np.where(combined["quarter"] == 4, "Q4", "Q1-Q3")
    contingency = pd.crosstab(combined["season"], combined["is_return"])

    chi2, p, dof, expected = stats.chi2_contingency(contingency)
    n = contingency.values.sum()
    min_dim = min(contingency.shape) - 1
    cramers_v = (
        float(np.sqrt(chi2 / (n * min_dim))) if n > 0 and min_dim > 0 else None
    )

    return {
        "test": "Chi-Square (Q4)",
        "contingency_table": contingency.to_dict(),
        "chi2": float(chi2),
        "p_value": float(p),
        "dof": int(dof),
        "expected_min": float(expected.min()),
        "cramers_v": cramers_v,
        "significant": bool(p < 0.05),
    }


def welch_log_order_test(sales_df: pd.DataFrame) -> Dict[str, Any]:
    """Welch's t-test on log-transformed order values."""
    invoice_df = _invoice_totals(sales_df)
    if invoice_df.empty:
        return {"test": "Welch t-test (log)", "error": "empty_data"}

    counts = (
        invoice_df.groupby("Customer ID")["Invoice"].nunique().rename("n_invoices")
    )
    invoice_df = invoice_df.merge(counts, on="Customer ID", how="left")
    repeat = np.log1p(
        invoice_df.loc[invoice_df["n_invoices"] > 1, "InvoiceTotal"].dropna()
    )
    onetime = np.log1p(
        invoice_df.loc[invoice_df["n_invoices"] == 1, "InvoiceTotal"].dropna()
    )

    if len(repeat) < 2 or len(onetime) < 2:
        return {"test": "Welch t-test (log)", "error": "insufficient_group_size"}

    t_stat, p = stats.ttest_ind(repeat, onetime, equal_var=False)
    return {
        "test": "Welch t-test (log)",
        "t_stat": float(t_stat),
        "p_value": float(p),
        "significant": bool(p < 0.05),
    }


def spearman_freq_monetary(rfm_df: pd.DataFrame) -> Dict[str, Any]:
    """Spearman correlation: order frequency vs monetary value."""
    if rfm_df.empty or len(rfm_df) < 3:
        return {"test": "Spearman", "error": "insufficient_data"}
    rho, p = stats.spearmanr(rfm_df["Frequency"], rfm_df["Monetary"])
    return {
        "test": "Spearman",
        "rho": float(rho),
        "p_value": float(p),
        "significant": bool(p < 0.05),
    }


def ks_order_distribution(sales_df: pd.DataFrame) -> Dict[str, Any]:
    """Kolmogorov-Smirnov test: repeat vs one-time order value distributions."""
    invoice_df = _invoice_totals(sales_df)
    if invoice_df.empty:
        return {"test": "KS", "error": "empty_data"}

    counts = (
        invoice_df.groupby("Customer ID")["Invoice"].nunique().rename("n_invoices")
    )
    invoice_df = invoice_df.merge(counts, on="Customer ID", how="left")
    repeat = invoice_df.loc[invoice_df["n_invoices"] > 1, "InvoiceTotal"].dropna()
    onetime = invoice_df.loc[invoice_df["n_invoices"] == 1, "InvoiceTotal"].dropna()

    if len(repeat) < 2 or len(onetime) < 2:
        return {"test": "KS", "error": "insufficient_group_size"}

    ks_stat, p = stats.ks_2samp(repeat, onetime)
    return {
        "test": "KS",
        "ks_stat": float(ks_stat),
        "p_value": float(p),
        "significant": bool(p < 0.05),
    }


def run_all_tests(
    sales_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    rfm_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Run the complete statistical suite."""
    return {
        "mann_whitney_repeat_vs_onetime": mann_whitney_repeat_vs_onetime(sales_df),
        "kruskal_country_aov": kruskal_country_aov(sales_df),
        "chi_square_return_rate_price_tier": chi_square_return_rate_price_tier(
            sales_df, returns_df
        ),
        "chi_square_return_rate_q4": chi_square_return_rate_q4(sales_df, returns_df),
        "welch_log_order_test": welch_log_order_test(sales_df),
        "spearman_freq_monetary": spearman_freq_monetary(rfm_df),
        "ks_order_distribution": ks_order_distribution(sales_df),
    }
