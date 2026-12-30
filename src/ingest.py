#!/usr/bin/env python3
"""
Data ingestion for the UCI Online Retail II dataset (ID 502).

UCI marks dataset 502 as non‑importable via `ucimlrepo`, so this script
supports:
- local XLSX  (data/raw/online_retail_II.xlsx)
- local ZIP   (data/raw/online_retail_ii.zip)
- ucimlrepo   (best‑effort; may raise DatasetNotFoundError)
- direct ZIP download from UCI static URL

The workbook has two sheets ("Year 2009-2010" and "Year 2010-2011");
both are read and concatenated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Optional
from urllib.request import urlopen

import pandas as pd
from ucimlrepo import fetch_ucirepo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORTS_DIR = PROJECT_ROOT / "reports"
RAW_CSV = RAW_DIR / "online_retail_II.csv"
RAW_XLSX = RAW_DIR / "online_retail_II.xlsx"
RAW_ZIP = RAW_DIR / "online_retail_ii.zip"
AUDIT_JSON = REPORTS_DIR / "audit_summary.json"

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

COLUMN_MAP = {
    "InvoiceNo": "Invoice",
    "Invoice": "Invoice",
    "StockCode": "StockCode",
    "Description": "Description",
    "Quantity": "Quantity",
    "InvoiceDate": "InvoiceDate",
    "UnitPrice": "Price",
    "Price": "Price",
    "CustomerID": "Customer ID",
    "Customer ID": "Customer ID",
    "Country": "Country",
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {col: COLUMN_MAP[col] for col in df.columns if col in COLUMN_MAP}
    return df.rename(columns=rename_map)


def _read_excel_all_sheets(path: Path) -> pd.DataFrame:
    """Read every sheet of the workbook and concatenate."""
    sheets = pd.read_excel(path, sheet_name=None)
    frames = [frame for frame in sheets.values() if not frame.empty]
    if not frames:
        raise RuntimeError(f"No non‑empty sheets found in {path}")
    df = pd.concat(frames, ignore_index=True)
    return _normalize_columns(df)


def _extract_zip(zip_path: Path) -> Path:
    """Extract the XLSX from the UCI ZIP and return the extracted path."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        xlsx_members = [m for m in zf.namelist() if m.lower().endswith(".xlsx")]
        if not xlsx_members:
            raise RuntimeError(f"No .xlsx found inside {zip_path}")
        zf.extract(xlsx_members[0], RAW_DIR)
        extracted = RAW_DIR / Path(xlsx_members[0]).name
        if extracted != RAW_XLSX:
            extracted.replace(RAW_XLSX)
        return RAW_XLSX


def _download_uci_zip() -> Path:
    """Download the UCI ZIP to data/raw/ and return its path."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {UCI_ZIP_URL} …")
    with urlopen(UCI_ZIP_URL, timeout=120) as resp, RAW_ZIP.open("wb") as fh:
        fh.write(resp.read())
    return RAW_ZIP


def _sha256(path: Path) -> str:
    hash_obj = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            hash_obj.update(chunk)
    return hash_obj.hexdigest()


def _write_audit(df: pd.DataFrame, source: str) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    date_min = date_max = None
    if "InvoiceDate" in df.columns:
        parsed = pd.to_datetime(df["InvoiceDate"], errors="coerce")
        date_min = str(parsed.min())
        date_max = str(parsed.max())
    audit = {
        "source": source,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "date_min": date_min,
        "date_max": date_max,
        "checksum_sha256": _sha256(RAW_CSV) if RAW_CSV.exists() else None,
    }
    with AUDIT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2, default=str)


def fetch_and_cache(refresh: bool = False) -> pd.DataFrame:
    """
    Fetch Online Retail II from local cache, XLSX, ZIP, or UCI.

    Priority order:
        1. Local CSV cache (``data/raw/online_retail_II.csv``) unless ``refresh``
        2. Local XLSX (``data/raw/online_retail_II.xlsx``)
        3. Local ZIP (``data/raw/online_retail_ii.zip``)
        4. ``ucimlrepo.fetch_ucirepo(id=502)`` API
        5. Direct download from the UCI static ZIP endpoint

    Returns a DataFrame with normalised column names.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Local CSV cache (fast path)
    if RAW_CSV.exists() and not refresh:
        df = pd.read_csv(RAW_CSV).drop_duplicates()
        df = _normalize_columns(df)
        _write_audit(df, source="local_csv_cache")
        return df

    # 2. Local XLSX
    if RAW_XLSX.exists() and not refresh:
        df = _read_excel_all_sheets(RAW_XLSX)
        df.to_csv(RAW_CSV, index=False)
        _write_audit(df, source="local_xlsx")
        return df

    # 3. Local ZIP
    if RAW_ZIP.exists() and not refresh:
        xlsx = _extract_zip(RAW_ZIP)
        df = _read_excel_all_sheets(xlsx)
        df.to_csv(RAW_CSV, index=False)
        _write_audit(df, source="local_zip")
        return df

    # 4. ucimlrepo (best effort — may fail for id=502)
    try:
        dataset = fetch_ucirepo(id=502)
        df = dataset.data.features.copy()
        df = _normalize_columns(df)
        df.to_csv(RAW_CSV, index=False)
        _write_audit(df, source="ucimlrepo_api")
        return df
    except Exception as exc:  # noqa: BLE001
        print(f"ucimlrepo failed: {exc}")
        print("Falling back to direct UCI ZIP download …")

    # 5. Direct UCI ZIP download
    try:
        zip_path = _download_uci_zip()
        xlsx = _extract_zip(zip_path)
        df = _read_excel_all_sheets(xlsx)
        df.to_csv(RAW_CSV, index=False)
        _write_audit(df, source="uci_static_zip")
        return df
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Could not obtain the dataset automatically. "
            "Download the ZIP manually from "
            f"{UCI_ZIP_URL} and place online_retail_II.xlsx "
            f"or online_retail_ii.zip under {RAW_DIR}. "
            f"Underlying error: {exc}"
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Online Retail II data.")
    parser.add_argument("--refresh", action="store_true", help="Force re‑fetch.")
    args = parser.parse_args()
    df = fetch_and_cache(refresh=args.refresh)
    print(f"Ingested {len(df):,} rows with columns: {list(df.columns)}")


if __name__ == "__main__":
    main()
