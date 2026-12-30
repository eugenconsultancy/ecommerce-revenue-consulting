#!/usr/bin/env python3
"""
Cleaning and audit pipeline for Online Retail II.

Separates:
- `returns_df`: C‑prefixed cancellations
- `adjustments_df`: non‑product fees, zero/negative prices, non‑positive quantities
- `sales_df`: genuine product sales
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

ADJUSTMENT_CODES = {"POST", "D", "M", "BANK CHARGES"}


def _ensure_string(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Convert specified columns to pandas string dtype if present."""
    for col in cols:
        if col in df.columns:
            df[col] = df[col].astype("string")
    return df


def clean_retail_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Clean raw retail data.

    Returns
    -------
    sales_df : genuine product sales
    returns_df : C‑prefixed cancellations
    adjustments_df : non‑product fees and price/quantity anomalies
    audit_table : before/after audit summary
    """
    if df.empty:
        empty = pd.DataFrame()
        return empty, empty, empty, empty

    work = df.copy()
    work = _ensure_string(work, ["Invoice", "StockCode", "Description", "Country"])

    if "InvoiceDate" in work.columns:
        work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")
    else:
        work["InvoiceDate"] = pd.NaT

    for col in ("Quantity", "Price"):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
        else:
            work[col] = np.nan

    work = work.dropna(subset=["Invoice", "StockCode", "Quantity", "Price"])

    # 1. Separate cancellations
    is_cancellation = work["Invoice"].str.startswith("C", na=False)
    returns_df = work[is_cancellation].copy()
    work = work[~is_cancellation].copy()

    # 2. Separate adjustments and anomalies
    stock_upper = work["StockCode"].str.upper().str.strip()
    is_adjustment_code = stock_upper.isin(ADJUSTMENT_CODES)
    is_zero_or_negative_price = work["Price"] <= 0
    is_non_positive_quantity = work["Quantity"] <= 0

    adjustments_mask = (
        is_adjustment_code | is_zero_or_negative_price | is_non_positive_quantity
    )
    adjustments_df = work[adjustments_mask].copy()
    sales_df = work[~adjustments_mask].copy()

    # 3. Flag missing customer IDs
    for frame in (sales_df, returns_df, adjustments_df):
        frame["has_customer_id"] = frame["Customer ID"].notna()

    # 4. Compute TotalRevenue
    for frame in (sales_df, returns_df, adjustments_df):
        frame["TotalRevenue"] = frame["Quantity"] * frame["Price"]

    # 5. Audit table
    audit_rows = []

    def add_row(stage: str, data: pd.DataFrame, note: str = "") -> None:
        revenue = (
            float(data["TotalRevenue"].sum())
            if "TotalRevenue" in data.columns
            else float("nan")
        )
        missing_share = (
            float(data["Customer ID"].isna().mean())
            if "Customer ID" in data.columns
            else float("nan")
        )
        audit_rows.append(
            {
                "stage": stage,
                "rows": len(data),
                "revenue": revenue,
                "missing_customer_id_share": missing_share,
                "note": note,
            }
        )

    raw_revenue = (
        df["Quantity"] * df["Price"]
        if {"Quantity", "Price"}.issubset(df.columns)
        else pd.Series(dtype=float)
    )
    add_row("raw", df.assign(TotalRevenue=raw_revenue), "raw input")
    add_row("sales", sales_df, "product sales, positive quantity & price")
    add_row("returns", returns_df, "C‑prefixed cancellations")
    add_row("adjustments", adjustments_df, "non‑product fees & anomalies")

    audit_table = pd.DataFrame(audit_rows)
    return sales_df, returns_df, adjustments_df, audit_table
