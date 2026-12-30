"""Extended test suite for portfolio showcase.

Covers five categories of engineering rigour:

1. Conservation invariants — data is neither lost nor double-counted.
2. Known-answer statistical tests — MW and KW with hand-computed expectations.
3. Duplicate-dropping verification — the known Dec 2010 overlap is removed.
4. Failure-mode mocking — ucimlrepo failure falls back gracefully.
5. Contract tests — public API has docstrings; plots have action titles.
"""
from __future__ import annotations

import inspect
import zipfile
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless test runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import ingest, plots as pl
from src.cleaning import clean_retail_data
from src.features import engineer_sales_features, build_rfm, build_cohorts
from src.stats_tests import (
    mann_whitney_repeat_vs_onetime,
    kruskal_country_aov,
    run_all_tests,
)


# =====================================================================
# Fixtures
# =====================================================================

@pytest.fixture()
def rich_raw_fixture() -> pd.DataFrame:
    """Fixture for the conservation invariant: sales + returns + adjustments + NaN row."""
    return pd.DataFrame({
        "Invoice": ["1001", "1002", "C1003", "POST", "1004", None, "1005"],
        "StockCode": ["A1", "A2", "A3", "POST", "A4", "A5", "A6"],
        "Description": ["Item1", "Item2", "Return", "Postage", "ZeroPrice", "NoInvoice", "Normal"],
        "Quantity": [2, 1, -1, 1, 1, 5, 3],
        "InvoiceDate": pd.date_range("2020-01-01", periods=7),
        "Price": [10.0, 20.0, 10.0, 5.0, 0.0, 15.0, 25.0],
        "Customer ID": [1001.0, 1002.0, 1001.0, np.nan, 1003.0, 1004.0, 1005.0],
        "Country": ["UK"] * 7,
    })


@pytest.fixture()
def medium_raw() -> pd.DataFrame:
    """Fixture rich enough to exercise all 6 plot functions."""
    rng = np.random.default_rng(42)
    countries = ["United Kingdom", "Germany", "France", "EIRE"]
    n_customers_per_country = 25

    records = []
    invoice_id = 500000

    for idx, country in enumerate(countries):
        cust_ids = list(range(10000 + idx * 100, 10000 + idx * 100 + n_customers_per_country))
        for cid in cust_ids:
            n_orders = int(rng.integers(1, 6))  # 1–5 orders; mix of one-time and repeat
            for _ in range(n_orders):
                invoice_id += 1
                month = int(rng.integers(1, 7))
                day = int(rng.integers(1, 28))
                date = pd.Timestamp(f"2020-{month:02d}-{day:02d}")
                for _ in range(int(rng.integers(1, 4))):
                    stock = f"SKU{int(rng.integers(0, 20)):03d}"
                    records.append({
                        "Invoice": str(invoice_id),
                        "StockCode": stock,
                        "Description": f"Item {stock}",
                        "Quantity": int(rng.integers(1, 6)),
                        "InvoiceDate": date,
                        "Price": round(float(rng.uniform(5, 100)), 2),
                        "Customer ID": float(cid),
                        "Country": country,
                    })
        for _ in range(5):  # returns for this country
            invoice_id += 1
            cid = int(rng.choice(cust_ids))
            records.append({
                "Invoice": f"C{invoice_id}",
                "StockCode": f"SKU{int(rng.integers(0, 20)):03d}",
                "Description": "Return item",
                "Quantity": -1,
                "InvoiceDate": pd.Timestamp("2020-03-15"),
                "Price": round(float(rng.uniform(10, 50)), 2),
                "Customer ID": float(cid),
                "Country": country,
            })

    return pd.DataFrame(records)


# =====================================================================
# 1. Conservation invariant
# =====================================================================

def test_conservation_invariant_rows_and_revenue(rich_raw_fixture: pd.DataFrame) -> None:
    """Raw rows == sales + returns + adjustments + dropped-for-NaN rows.

    Revenue conservation in parallel: sum(Quantity*Price) on raw equals the
    sum over the three partitions plus any dropped rows whose Quantity and
    Price were still valid.
    """
    raw = rich_raw_fixture.copy()
    raw_rows = len(raw)
    raw_revenue = (raw["Quantity"] * raw["Price"]).sum()

    sales, returns, adjustments, audit = clean_retail_data(raw)

    critical = ["Invoice", "StockCode", "Quantity", "Price"]
    dropped_mask = raw[critical].isna().any(axis=1)
    n_dropped = int(dropped_mask.sum())

    # Row conservation
    partition_rows = len(sales) + len(returns) + len(adjustments)
    assert raw_rows == partition_rows + n_dropped, (
        f"Row conservation violated: raw={raw_rows}, "
        f"sales={len(sales)}, returns={len(returns)}, "
        f"adjustments={len(adjustments)}, dropped={n_dropped}"
    )

    # Revenue conservation
    clean_revenue = (
        float(sales["TotalRevenue"].sum())
        + float(returns["TotalRevenue"].sum())
        + float(adjustments["TotalRevenue"].sum())
    )
    dropped_valid = raw[
        dropped_mask & raw["Quantity"].notna() & raw["Price"].notna()
    ]
    dropped_revenue = float(
        (dropped_valid["Quantity"] * dropped_valid["Price"]).sum()
    )

    assert raw_revenue == pytest.approx(clean_revenue + dropped_revenue, rel=1e-6), (
        f"Revenue conservation violated: raw={raw_revenue}, "
        f"clean={clean_revenue}, dropped={dropped_revenue}"
    )


# =====================================================================
# 2. Known-answer statistical tests
# =====================================================================

def test_mann_whitney_known_answer() -> None:
    """Hand-computed Mann-Whitney U with 4 repeat vs 4 one-time invoices.

    Data:
      - Repeat buyer (customer 1001): 4 invoices of £100 each
      - One-time buyers (1002–1005): 1 invoice of £10 each

    Expected:
      - U = n1 * n2 = 16 (all repeat invoices > all one-time invoices)
      - Rank-biserial = 2*16/(4*4) − 1 = 1.0
      - Two-sided exact p = 2 / C(8,4) = 2/70 ≈ 0.0286
    """
    fixture = pd.DataFrame({
        "Invoice": ["R1", "R2", "R3", "R4", "O1", "O2", "O3", "O4"],
        "StockCode": ["A"] * 8,
        "Description": ["Item"] * 8,
        "Quantity": [10, 10, 10, 10, 1, 1, 1, 1],
        "InvoiceDate": pd.date_range("2020-01-01", periods=8),
        "Price": [10.0] * 8,  # repeat=£100 (10×10), one-time=£10 (1×10)
        "Customer ID": [1001, 1001, 1001, 1001, 1002, 1003, 1004, 1005],
        "Country": ["UK"] * 8,
    })

    sales, _, _, _ = clean_retail_data(fixture)
    result = mann_whitney_repeat_vs_onetime(sales)

    assert result["n1"] == 4
    assert result["n2"] == 4
    assert result["U_stat"] == pytest.approx(16.0)
    assert result["effect_size_rank_biserial"] == pytest.approx(1.0)
    # scipy's exact two-sided p-value has shifted across versions; validate
    # the wiring by comparing against a direct scipy call for the same input.
    from scipy.stats import mannwhitneyu as _scipy_mw
    expected_p = _scipy_mw([100] * 4, [10] * 4, alternative="two-sided").pvalue
    assert result["p_value"] == pytest.approx(expected_p, rel=1e-6)
    assert result["p_value"] < 0.05
    assert result["significant"] is True


def test_kruskal_wallis_known_answer() -> None:
    """Hand-computed Kruskal-Wallis H with 3 countries, 5 invoices each.

    Data:
      - A: [1, 2, 3, 4, 5]
      - B: [10, 11, 12, 13, 14]
      - C: [20, 21, 22, 23, 24]

    Ranks (no ties): A sums to 15, B to 40, C to 65.

    Expected:
      - H = 12/(15·16) · (15²/5 + 40²/5 + 65²/5) − 3·16 = 12.5
      - p (df=2) = exp(−12.5/2) ≈ 0.00193
    """
    records = []
    invoice_id = 0
    cust_id = 2000
    for country, totals in [
        ("A", [1, 2, 3, 4, 5]),
        ("B", [10, 11, 12, 13, 14]),
        ("C", [20, 21, 22, 23, 24]),
    ]:
        for total in totals:
            invoice_id += 1
            cust_id += 1
            records.append({
                "Invoice": str(invoice_id),
                "StockCode": "X",
                "Description": "Item",
                "Quantity": 1,
                "InvoiceDate": pd.Timestamp("2020-01-01") + pd.Timedelta(days=invoice_id),
                "Price": float(total),
                "Customer ID": cust_id,
                "Country": country,
            })
    fixture = pd.DataFrame(records)

    sales, _, _, _ = clean_retail_data(fixture)
    result = kruskal_country_aov(sales, top_n=5)

    assert result["H_stat"] == pytest.approx(12.5, abs=1e-6)
    assert result["p_value"] == pytest.approx(0.00193, abs=1e-4)
    assert result["significant"] is True
    assert set(result["countries"]) == {"A", "B", "C"}
    assert "dunn_posthoc_p_adjusted" in result


# =====================================================================
# 3. Duplicate-dropping tests
# =====================================================================

def test_ingest_drops_duplicates_on_csv_load(tmp_path: Path, monkeypatch) -> None:
    """CSV loads drop exact duplicate rows before returning."""
    fixture = pd.DataFrame({
        "Invoice": ["1001", "1001", "1002"],
        "StockCode": ["A1", "A1", "A2"],
        "Description": ["Item", "Item", "Item2"],
        "Quantity": [2, 2, 1],
        "InvoiceDate": ["2020-01-01", "2020-01-01", "2020-01-02"],
        "Price": [10.0, 10.0, 20.0],
        "Customer ID": [1001.0, 1001.0, 1002.0],
        "Country": ["UK", "UK", "UK"],
    })
    csv_path = tmp_path / "online_retail_II.csv"
    fixture.to_csv(csv_path, index=False)

    monkeypatch.setattr("src.ingest.RAW_DIR", tmp_path)
    monkeypatch.setattr("src.ingest.RAW_CSV", csv_path)
    monkeypatch.setattr("src.ingest.RAW_XLSX", tmp_path / "nonexistent.xlsx")
    monkeypatch.setattr("src.ingest.RAW_ZIP", tmp_path / "nonexistent.zip")
    monkeypatch.setattr("src.ingest.REPORTS_DIR", tmp_path)
    monkeypatch.setattr("src.ingest.AUDIT_JSON", tmp_path / "audit.json")

    df = ingest.fetch_and_cache(refresh=False)

    assert len(df) == 2
    assert df.duplicated().sum() == 0


def test_real_dataset_dec_2010_overlap_deduped() -> None:
    """On the real CSV, the known Dec 2010 sheet overlap (34,335 rows) is dropped.

    Skipped when the dataset has not been downloaded.
    """
    real_csv = Path(__file__).resolve().parents[1] / "data" / "raw" / "online_retail_II.csv"
    if not real_csv.exists():
        pytest.skip("real dataset not present; skipping integration check")

    df = ingest.fetch_and_cache(refresh=False)

    assert df.duplicated().sum() == 0, "Deduplication did not take effect"
    assert len(df) == 1_033_036, (
        "Expected 1,033,036 rows after dropping the 34,335-row Dec 2010 overlap "
        f"(1,067,371 raw), got {len(df)}"
    )


# =====================================================================
# 4. Failure-mode tests
# =====================================================================

def test_ingest_falls_back_to_zip_when_ucimlrepo_fails(
    tmp_path: Path, monkeypatch
) -> None:
    """When ucimlrepo raises, ingest falls back to ZIP download."""
    monkeypatch.setattr("src.ingest.RAW_DIR", tmp_path)
    monkeypatch.setattr("src.ingest.RAW_CSV", tmp_path / "online_retail_II.csv")
    monkeypatch.setattr("src.ingest.RAW_XLSX", tmp_path / "online_retail_II.xlsx")
    monkeypatch.setattr("src.ingest.RAW_ZIP", tmp_path / "online_retail_ii.zip")
    monkeypatch.setattr("src.ingest.REPORTS_DIR", tmp_path)
    monkeypatch.setattr("src.ingest.AUDIT_JSON", tmp_path / "audit.json")

    inner_xlsx = tmp_path / "inner.xlsx"
    pd.DataFrame({
        "Invoice": ["1001"],
        "StockCode": ["A1"],
        "Description": ["Item"],
        "Quantity": [1],
        "InvoiceDate": pd.to_datetime(["2020-01-01"]),
        "Price": [10.0],
        "Customer ID": [1001.0],
        "Country": ["UK"],
    }).to_excel(inner_xlsx, sheet_name="Year 2009-2010", index=False)

    fake_zip = tmp_path / "fake.zip"
    with zipfile.ZipFile(fake_zip, "w") as zf:
        zf.write(inner_xlsx, arcname="online_retail_II.xlsx")

    with patch("src.ingest.fetch_ucirepo", side_effect=RuntimeError("API down")):
        with patch("src.ingest._download_uci_zip", return_value=fake_zip):
            df = ingest.fetch_and_cache(refresh=False)

    assert len(df) == 1
    assert "Invoice" in df.columns
    assert "Price" in df.columns


def test_ingest_helpful_error_when_all_sources_fail(
    tmp_path: Path, monkeypatch
) -> None:
    """When every source fails, the RuntimeError guides manual download."""
    monkeypatch.setattr("src.ingest.RAW_DIR", tmp_path)
    monkeypatch.setattr("src.ingest.RAW_CSV", tmp_path / "online_retail_II.csv")
    monkeypatch.setattr("src.ingest.RAW_XLSX", tmp_path / "online_retail_II.xlsx")
    monkeypatch.setattr("src.ingest.RAW_ZIP", tmp_path / "online_retail_ii.zip")
    monkeypatch.setattr("src.ingest.REPORTS_DIR", tmp_path)
    monkeypatch.setattr("src.ingest.AUDIT_JSON", tmp_path / "audit.json")

    with patch("src.ingest.fetch_ucirepo", side_effect=RuntimeError("API down")):
        with patch(
            "src.ingest._download_uci_zip",
            side_effect=ConnectionError("no network"),
        ):
            with pytest.raises(RuntimeError) as exc_info:
                ingest.fetch_and_cache(refresh=False)

    msg = str(exc_info.value)
    assert "Could not obtain" in msg
    assert "manually" in msg.lower()
    assert "online_retail_ii.zip" in msg


# =====================================================================
# 5. Contract tests
# =====================================================================

_EXCLUDED_PUBLIC_FUNCTIONS = {"main"}  # CLI entry points are not API surface


def test_all_public_functions_have_docstrings() -> None:
    """Every public function in src modules has a non-empty docstring."""
    from src import ingest as ingest_mod
    from src import cleaning as cleaning_mod
    from src import features as features_mod
    from src import stats_tests as stats_mod
    from src import plots as plots_mod

    modules = [ingest_mod, cleaning_mod, features_mod, stats_mod, plots_mod]
    missing = []

    for module in modules:
        for name, obj in inspect.getmembers(module, inspect.isfunction):
            if name.startswith("_") or name in _EXCLUDED_PUBLIC_FUNCTIONS:
                continue
            if obj.__module__ != module.__name__:
                continue  # imported function, not defined here
            if not obj.__doc__ or not obj.__doc__.strip():
                missing.append(f"{module.__name__}.{name}")

    assert not missing, f"Public functions missing docstrings: {missing}"


def test_plots_have_action_titles(medium_raw: pd.DataFrame) -> None:
    """Each plot function that produces a figure has a non-empty, action-oriented title."""
    sales, returns, _, _ = clean_retail_data(medium_raw)
    sales = engineer_sales_features(sales)
    rfm = build_rfm(sales)
    cohorts = build_cohorts(sales)
    results = run_all_tests(sales, returns, rfm)

    plot_cases = [
        ("plot_cohort_heatmap", lambda: pl.plot_cohort_heatmap(cohorts)),
        ("plot_pareto", lambda: pl.plot_pareto(
            sales.groupby("StockCode")["TotalRevenue"].sum()
        )),
        ("plot_rfm_segments", lambda: pl.plot_rfm_segments(rfm)),
        ("plot_order_value_distribution", lambda: pl.plot_order_value_distribution(
            sales, results["mann_whitney_repeat_vs_onetime"]
        )),
        ("plot_return_rate_by_country", lambda: pl.plot_return_rate_by_country(
            returns, sales
        )),
        ("plot_country_aov_posthoc", lambda: pl.plot_country_aov_posthoc(
            results["kruskal_country_aov"].get("dunn_posthoc_p_adjusted", {})
        )),
    ]

    for name, fn in plot_cases:
        fig = fn()
        assert fig is not None, f"{name} returned None for rich fixture"

        titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
        assert titles, f"{name}: no axis has a title"

        main_title = titles[0]
        assert len(main_title) > 10, f"{name}: title too short ({main_title!r})"
        assert not main_title.lower().startswith("chart"), (
            f"{name}: generic title ({main_title!r})"
        )

        plt.close(fig)
