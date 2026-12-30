#!/usr/bin/env python3
"""Generate a synthetic Online Retail II-shaped CSV for smoke testing."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "online_retail_II.csv"

rng = np.random.default_rng(42)

N_CUSTOMERS = 250
N_TRANSACTIONS = 12_000
START = pd.Timestamp("2010-01-01")
END = pd.Timestamp("2011-12-31")

# Customers: 60% UK, 40% spread across 10 countries (so each gets ~480 invoices)
customer_ids = [10000 + i for i in range(N_CUSTOMERS)]
uk_customers = customer_ids[:150]
other_customers = customer_ids[150:]
other_countries = [
    "Germany", "France", "EIRE", "Netherlands", "Spain",
    "Switzerland", "Belgium", "Australia", "Sweden", "Norway",
]

cust_country: dict[int, str] = {}
for c in uk_customers:
    cust_country[c] = "United Kingdom"
for c, country in zip(other_customers, np.repeat(other_countries, 10)):
    cust_country[c] = country

# Products: 500 SKUs, Pareto-ish prices
N_PRODUCTS = 500
product_codes = [f"SKU{i:04d}" for i in range(N_PRODUCTS)]
product_prices = np.clip(
    np.round(rng.lognormal(mean=2.0, sigma=1.0, size=N_PRODUCTS), 2), 0.5, 500.0
)

# Date weights: Q4 boost
dates = pd.date_range(START, END, freq="D")
weights = np.array([3.0 if d.month in (11, 12) else 1.0 for d in dates])
weights = weights / weights.sum()

records: list[dict] = []
invoice_counter = 500_000

for _ in range(N_TRANSACTIONS):
    # Customer + country
    if rng.random() < 0.10:
        cust = np.nan
        country = "United Kingdom"
    else:
        cust = int(rng.choice(customer_ids))
        country = cust_country[cust]

    date = rng.choice(dates, p=weights)
    is_cancellation = rng.random() < 0.13
    is_adjustment = (not is_cancellation) and (rng.random() < 0.05)

    invoice_counter += 1
    if is_cancellation:
        invoice = f"C{invoice_counter}"
    else:
        invoice = str(invoice_counter)

    if is_adjustment:
        stock = str(rng.choice(["POST", "D", "M", "BANK CHARGES"]))
        desc = stock.title()
    else:
        stock = str(rng.choice(product_codes))
        desc = f"Product {stock}"

    qty = -int(rng.integers(1, 10)) if is_cancellation else int(rng.integers(1, 20))

    if is_adjustment:
        price = float(rng.choice([0.0, -1.0, 5.0]))
    else:
        idx = int(stock.replace("SKU", "")) if stock.startswith("SKU") else -1
        price = float(product_prices[idx]) if idx >= 0 else 10.0
        if not is_cancellation and rng.random() < 0.02:
            price = 0.0

    records.append(
        {
            "InvoiceNo": invoice,
            "StockCode": stock,
            "Description": desc,
            "Quantity": qty,
            "InvoiceDate": date,
            "UnitPrice": price,
            "CustomerID": cust,
            "Country": country,
        }
    )

df = pd.DataFrame(records).sort_values("InvoiceDate").reset_index(drop=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)

print(f"Wrote {len(df):,} rows to {OUT}")
print(f"  cancellations: {df['InvoiceNo'].str.startswith('C').sum():,}")
print(f"  adjustments:   {df['StockCode'].isin(['POST','D','M','BANK CHARGES']).sum():,}")
print(f"  anonymous:     {df['CustomerID'].isna().sum():,}")
print(f"  countries:     {df['Country'].nunique()}")
