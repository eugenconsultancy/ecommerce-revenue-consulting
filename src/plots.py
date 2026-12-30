#!/usr/bin/env python3
"""
Publication-grade visualizations with action titles and `sns.despine`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 140

FIGURES_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _despine(ax: plt.Axes) -> None:
    sns.despine(top=True, right=True, ax=ax)


def plot_cohort_heatmap(cohort_df: pd.DataFrame, ax: Optional[plt.Axes] = None) -> Optional[plt.Figure]:
    """Cohort retention heatmap with cohort size context."""
    if cohort_df.empty:
        return None
    counts = (
        cohort_df.groupby(["CohortMonth", "CohortIndex"])["Customer ID"]
        .nunique()
        .reset_index()
    )
    pivot = counts.pivot(index="CohortMonth", columns="CohortIndex", values="Customer ID")
    if pivot.empty:
        return None
    sizes = pivot.iloc[:, 0]
    retention = pivot.divide(sizes, axis=0)

    fig, ax = plt.subplots(figsize=(12, 7)) if ax is None else (ax.figure, ax)
    sns.heatmap(
        retention,
        annot=True,
        fmt=".0%",
        cmap="Blues",
        vmin=0,
        vmax=1,
        ax=ax,
        cbar_kws={"label": "Retention rate"},
    )
    ax.set_title("Customer Retention Drops Sharply After Month 1 — Onboarding Needed", fontweight="bold")
    ax.set_xlabel("Months since first purchase")
    ax.set_ylabel("Cohort month")
    _despine(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cohort_retention_heatmap.png", bbox_inches="tight")
    return fig


def plot_pareto(sku_revenue: pd.Series, ax: Optional[plt.Axes] = None) -> Optional[plt.Figure]:
    """Pareto cumulative revenue curve with 80% reference line."""
    if sku_revenue.empty:
        return None
    sorted_rev = sku_revenue.sort_values(ascending=False)
    cum_pct = sorted_rev.cumsum() / sorted_rev.sum() * 100
    x = np.arange(len(sorted_rev))

    fig, ax = plt.subplots(figsize=(10, 6)) if ax is None else (ax.figure, ax)
    ax.bar(x, sorted_rev.values, color="steelblue", label="Revenue")
    ax.set_ylabel("Revenue (£)")
    ax.set_xlabel("SKU rank")
    ax2 = ax.twinx()
    ax2.plot(x, cum_pct.values, color="crimson", marker="o", label="Cumulative %")
    ax2.axhline(80, color="gray", linestyle="--", label="80% threshold")
    ax2.set_ylabel("Cumulative revenue share (%)")
    ax2.set_ylim(0, 105)
    ax.set_title("Top 20% of SKUs Generate ~80% of Revenue — Focus Margin Review", fontweight="bold")
    _despine(ax)
    _despine(ax2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pareto_revenue.png", bbox_inches="tight")
    return fig


def plot_rfm_segments(rfm_df: pd.DataFrame, ax: Optional[plt.Axes] = None) -> Optional[plt.Figure]:
    """Side-by-side customer count vs revenue share by RFM segment."""
    if rfm_df.empty:
        return None
    seg = (
        rfm_df.groupby("RFM_Segment")
        .agg(customers=("Customer ID", "nunique"), revenue=("Monetary", "sum"))
        .reset_index()
    )
    seg["revenue_share"] = seg["revenue"] / seg["revenue"].sum() * 100
    seg["customer_share"] = seg["customers"] / seg["customers"].sum() * 100
    seg = seg.sort_values("revenue_share", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6)) if ax is None else (ax.figure, ax)
    y = np.arange(len(seg))
    ax.barh(y, seg["customer_share"], height=0.4, label="Customer share", color="steelblue")
    ax.barh(y + 0.4, seg["revenue_share"], height=0.4, label="Revenue share", color="darkorange")
    ax.set_yticks(y + 0.2)
    ax.set_yticklabels(seg["RFM_Segment"])
    ax.set_xlabel("Share (%)")
    ax.set_title("Small Group of Champions Drives Disproportionate Revenue", fontweight="bold")
    ax.legend()
    _despine(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rfm_segments.png", bbox_inches="tight")
    return fig


def plot_order_value_distribution(
    sales_df: pd.DataFrame,
    test_result: Optional[dict] = None,
    ax: Optional[plt.Axes] = None,
) -> Optional[plt.Figure]:
    """Boxplot of order values for repeat vs one-time buyers (outlier-clipped)."""
    known = sales_df.dropna(subset=["Customer ID"]).copy()
    if known.empty:
        return None
    invoice_df = (
        known.groupby(["Customer ID", "Invoice"], as_index=False)["TotalRevenue"]
        .sum()
        .rename(columns={"TotalRevenue": "InvoiceTotal"})
    )
    counts = invoice_df.groupby("Customer ID")["Invoice"].nunique().rename("n_invoices")
    invoice_df = invoice_df.merge(counts, on="Customer ID", how="left")
    invoice_df["buyer_type"] = np.where(
        invoice_df["n_invoices"] > 1, "Repeat buyers", "One-time buyers"
    )
    upper = invoice_df["InvoiceTotal"].quantile(0.99)
    clipped = invoice_df[invoice_df["InvoiceTotal"] <= upper]

    fig, ax = plt.subplots(figsize=(8, 6)) if ax is None else (ax.figure, ax)
    sns.boxplot(
        data=clipped,
        x="buyer_type",
        y="InvoiceTotal",
        palette="muted",
        ax=ax,
        showfliers=False,
    )
    title = "Repeat Buyers Spend More per Order — Loyalty Programme Pays Off"
    if test_result and "p_value" in test_result:
        title += f"\nMann-Whitney p={test_result['p_value']:.3g}, r={test_result.get('effect_size_rank_biserial', 0):.2f}"
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Order value (£)")
    _despine(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "order_value_distribution.png", bbox_inches="tight")
    return fig


def plot_return_rate_by_country(
    returns_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
) -> Optional[plt.Figure]:
    """Return rate by country for countries with sufficient volume."""
    if returns_df.empty or sales_df.empty:
        return None
    ret = returns_df.groupby("Country")["Invoice"].nunique().rename("returns")
    sales = sales_df.groupby("Country")["Invoice"].nunique().rename("sales")
    combined = pd.concat([sales, ret], axis=1).fillna(0)
    combined["return_rate"] = combined["returns"] / (combined["sales"] + combined["returns"])
    combined = combined[combined["sales"] >= 50].sort_values("return_rate", ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(10, 6)) if ax is None else (ax.figure, ax)
    sns.barplot(x=combined["return_rate"], y=combined.index, palette="muted", ax=ax)
    ax.set_title("Top Countries by Return Rate — Review High-Ticket Refund Policies", fontweight="bold")
    ax.set_xlabel("Return rate")
    ax.set_ylabel("")
    _despine(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "return_rate_by_country.png", bbox_inches="tight")
    return fig


def plot_country_aov_posthoc(dunn_dict: dict, ax: Optional[plt.Axes] = None) -> Optional[plt.Figure]:
    """Heatmap of Dunn post-hoc adjusted p-values for country AOV."""
    if not dunn_dict:
        return None
    df = pd.DataFrame(dunn_dict)
    fig, ax = plt.subplots(figsize=(8, 6)) if ax is None else (ax.figure, ax)
    sns.heatmap(
        df.astype(float),
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        vmin=0,
        vmax=0.1,
        ax=ax,
        cbar_kws={"label": "Adjusted p-value"},
    )
    ax.set_title("Dunn Post-Hoc: Country AOV Differences (Holm-Adjusted)", fontweight="bold")
    _despine(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "country_aov_posthoc.png", bbox_inches="tight")
    return fig
