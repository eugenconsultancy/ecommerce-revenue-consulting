#!/usr/bin/env python3
"""
Feature engineering: RFM scores, customer segments, and cohort indices.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def _quartile_score(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Score a numeric series into quartiles (1–4) with a safe fallback."""
    if series.nunique() < 2:
        return pd.Series(1, index=series.index, dtype="int64")
    labels = [1, 2, 3, 4] if higher_is_better else [4, 3, 2, 1]
    try:
        return pd.qcut(series, q=4, labels=labels, duplicates="drop").astype("int64")
    except (ValueError, TypeError):
        pct = series.rank(pct=True)
        return np.ceil(pct * 4).clip(1, 4).astype("int64")


def engineer_sales_features(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Add derived time and revenue features."""
    df = sales_df.copy()
    if "InvoiceDate" in df.columns:
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
        df["InvoiceYear"] = df["InvoiceDate"].dt.year
        df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M")
    if {"Quantity", "Price"}.issubset(df.columns):
        df["TotalRevenue"] = df["Quantity"] * df["Price"]
    return df


def build_rfm(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Recency, Frequency, Monetary metrics and RFM segments."""
    if sales_df.empty or "Customer ID" not in sales_df.columns:
        return pd.DataFrame()

    known = sales_df.dropna(subset=["Customer ID"]).copy()
    if known.empty:
        return pd.DataFrame()

    known["InvoiceDate"] = pd.to_datetime(known["InvoiceDate"], errors="coerce")
    snapshot = known["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        known.groupby("Customer ID")
        .agg(
            Recency=("InvoiceDate", lambda x: (snapshot - x.max()).days),
            Frequency=("Invoice", "nunique"),
            Monetary=("TotalRevenue", "sum"),
        )
        .reset_index()
    )

    rfm["R_Score"] = _quartile_score(rfm["Recency"], higher_is_better=False)
    rfm["F_Score"] = _quartile_score(rfm["Frequency"], higher_is_better=True)
    rfm["M_Score"] = _quartile_score(rfm["Monetary"], higher_is_better=True)
    rfm["RFM_Segment"] = rfm.apply(_assign_segment, axis=1)
    return rfm


def _assign_segment(row: pd.Series) -> str:
    """Map RFM scores to actionable business segments."""
    r, f, m = row["R_Score"], row["F_Score"], row["M_Score"]
    if r >= 3 and f >= 3 and m >= 3:
        return "Champions"
    if f >= 3 and m >= 2 and r >= 2:
        return "Loyal Buyers"
    if r <= 2 and f >= 3 and m >= 3:
        return "At-Risk High Spenders"
    if r <= 2 and f <= 2 and m <= 2:
        return "Hibernating/Lost"
    return "Needs Attention"


def build_cohorts(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Compute cohort month and cohort index (months since first purchase)."""
    if sales_df.empty or "Customer ID" not in sales_df.columns:
        return pd.DataFrame()

    known = sales_df.dropna(subset=["Customer ID"]).copy()
    if known.empty:
        return pd.DataFrame()

    known["InvoiceDate"] = pd.to_datetime(known["InvoiceDate"], errors="coerce")
    known["InvoiceMonth"] = known["InvoiceDate"].dt.to_period("M")

    first_month = (
        known.groupby("Customer ID")["InvoiceMonth"].min().rename("CohortMonth")
    )
    known = known.merge(first_month, on="Customer ID", how="left")
    known["CohortIndex"] = (
        (known["InvoiceMonth"].dt.year - known["CohortMonth"].dt.year) * 12
        + (known["InvoiceMonth"].dt.month - known["CohortMonth"].dt.month)
    )
    return known
