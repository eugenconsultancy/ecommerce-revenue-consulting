#!/usr/bin/env python3
"""Unit tests for cleaning, RFM scoring, cohort index, and statistical outputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.cleaning import clean_retail_data
from src.features import build_rfm, build_cohorts
from src.stats_tests import run_all_tests


@pytest.fixture()
def sample_raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Invoice": ["536365", "536366", "C536367", "POST", "536368"],
            "StockCode": ["A1", "A2", "A3", "POST", "A4"],
            "Description": ["Item A", "Item B", "Return item", "Postage", "Zero price"],
            "Quantity": [2, 1, -1, 1, 1],
            "InvoiceDate": pd.to_datetime(
                ["2010-12-01", "2010-12-02", "2010-12-03", "2010-12-04", "2010-12-05"]
            ),
            "Price": [10.0, 20.0, 10.0, 5.0, 0.0],
            "Customer ID": [1001.0, 1002.0, 1001.0, np.nan, 1003.0],
            "Country": ["UK", "UK", "UK", "UK", "UK"],
        }
    )


def test_cleaning_separates_cancellations(sample_raw: pd.DataFrame) -> None:
    sales, returns, adjustments, audit = clean_retail_data(sample_raw)
    assert len(returns) == 1
    assert returns["Invoice"].str.startswith("C").all()
    assert len(sales) >= 1
    assert "POST" not in sales["StockCode"].str.upper().values


def test_cleaning_adjustments(sample_raw: pd.DataFrame) -> None:
    _, _, adjustments, _ = clean_retail_data(sample_raw)
    assert (adjustments["StockCode"].str.upper() == "POST").any()
    assert (adjustments["Price"] <= 0).any()


def test_audit_table_columns(sample_raw: pd.DataFrame) -> None:
    _, _, _, audit = clean_retail_data(sample_raw)
    assert list(audit.columns) == [
        "stage",
        "rows",
        "revenue",
        "missing_customer_id_share",
        "note",
    ]
    assert "sales" in audit["stage"].values


def test_rfm_scores(sample_raw: pd.DataFrame) -> None:
    sales, _, _, _ = clean_retail_data(sample_raw)
    rfm = build_rfm(sales)
    if not rfm.empty:
        assert rfm["R_Score"].between(1, 4).all()
        assert rfm["F_Score"].between(1, 4).all()
        assert rfm["M_Score"].between(1, 4).all()
        assert rfm["RFM_Segment"].notna().all()


def test_cohort_index(sample_raw: pd.DataFrame) -> None:
    sales, _, _, _ = clean_retail_data(sample_raw)
    cohorts = build_cohorts(sales)
    if not cohorts.empty:
        assert (cohorts["CohortIndex"] >= 0).all()
        assert cohorts["CohortMonth"].notna().all()


def test_statistical_output_schemas(sample_raw: pd.DataFrame) -> None:
    sales, returns, _, _ = clean_retail_data(sample_raw)
    rfm = build_rfm(sales)
    results = run_all_tests(sales, returns, rfm)
    for key in results:
        assert isinstance(results[key], dict)
    assert "mann_whitney_repeat_vs_onetime" in results
    assert "kruskal_country_aov" in results
    assert "chi_square_return_rate_price_tier" in results
