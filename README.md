# ecommerce-revenue-consulting

Consulting‑grade e‑commerce revenue analysis on the **UCI Online Retail II** dataset (ID 502).  
Built for portfolio and freelance proposals: every chart is paired with a “So What?” takeaway and an owner/action recommendation.

## Executive Framing

This repository answers three revenue questions with statistical rigour:

1. **Repeat buyers vs one‑time buyers** — Do repeat buyers spend significantly more per order?  
   *Mann‑Whitney U + rank‑biserial effect size.*
2. **International AOV differences** — Does order value differ across top countries?  
   *Kruskal‑Wallis + Dunn post‑hoc with Holm correction.*
3. **Return‑rate drivers** — Is return rate associated with price tier or Q4 seasonality?  
   *Chi‑square + Cramér’s V.*

Additional checks include Welch’s t‑test on log order values, Spearman correlation between frequency and monetary value, and a Kolmogorov‑Smirnov distributional test.

## Dataset

- **Source:** UCI Machine Learning Repository, *Online Retail II* (ID 502).
- **Scope:** UK‑based online retailer, 01/12/2009 – 09/12/2011, ~1.07M line items.
- **Schema:** `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`.
- **Ingestion:** `ucimlrepo.fetch_ucirepo(id=502)` with local CSV cache and XLSX fallback.

## Repository Structure

ecommerce-revenue-consulting/
├── data/
│ ├── raw/ # gitignored; cached dataset
│ └── processed/ # gitignored; optional intermediate outputs
├── src/
│ ├── ingest.py # ucimlrepo fetch + cache + audit JSON
│ ├── cleaning.py # returns/adjustments separation + audit table
│ ├── features.py # RFM, cohorts, customer segments
│ ├── stats_tests.py # full hypothesis‑testing suite
│ └── plots.py # publication‑grade visuals
├── notebooks/
│ ├── build_notebook.py # builds the .ipynb
│ └── ecommerce_analysis.ipynb
├── reports/
│ ├── audit_summary.json # row counts, date range, schema, checksum
│ ├── executive_report.html
│ └── figures/ # exported PNGs
├── tests/
│ └── test_pipeline.py # pytest unit tests
├── requirements.txt
└── README.md

text

## Setup (Git Bash on Windows)

```bash
mkdir -p ecommerce-revenue-consulting/{data/raw,data/processed,src,notebooks,reports,tests}
cd ecommerce-revenue-consulting
python -m venv .venv
source .venv/Scripts/activate
pip install --upgrade pip
pip install -r requirements.txt
Usage
1. Ingest data
bash
python -m src.ingest
# force re‑fetch from UCI:
python -m src.ingest --refresh
2. Build the notebook
bash
python notebooks/build_notebook.py
3. Execute the notebook and export the client report
bash
jupyter nbconvert --to notebook --execute notebooks/ecommerce_analysis.ipynb --output notebooks/ecommerce_analysis.ipynb
jupyter nbconvert --to html --no-input notebooks/ecommerce_analysis.ipynb --output reports/executive_report.html
4. Run tests
bash
pytest -q
Statistical Tests Included
Business Question	Test	Effect Size / Post‑hoc
Repeat vs one‑time buyer AOV	Mann‑Whitney U	Rank‑biserial correlation
AOV across top countries	Kruskal‑Wallis	Dunn post‑hoc (Holm)
Return rate vs price tier	Chi‑square	Cramér’s V
Return rate vs Q4	Chi‑square	Cramér’s V
Log order value difference	Welch’s t‑test	—
Frequency vs monetary value	Spearman correlation	ρ
Order value distributions	Kolmogorov‑Smirnov	—
How ucimlrepo Is Used (Best Practices)
ucimlrepo is a Python wrapper around the UCI ML Repository API.
fetch_ucirepo(id=502) returns an object with .data.features, .data.targets, .data.ids, plus variable metadata.

Best practices applied here:

Cache & decouple: Fetch once in src/ingest.py, save to data/raw/online_retail_II.csv, and let downstream modules read the local cache unless --refresh is passed.

Explicit fallback: try/except around the API call with a local XLSX fallback (data/raw/online_retail_II.xlsx).

Type safety: Invoice and StockCode are kept as strings so C‑prefixed cancellations and leading zeros are never corrupted.

Reproducibility: requirements.txt pins minimum versions; reports/audit_summary.json records row counts, date range, schema, and SHA256 checksum.

Column normalisation: InvoiceNo → Invoice, UnitPrice → Price, CustomerID → Customer ID before analysis.

Cleaning Rules
Returns: invoices starting with C are separated into returns_df (not deleted) so return rates can be calculated without inflating refunds with accounting reversals.

Adjustments: non‑product stock codes (POST, D, M, BANK CHARGES) and zero/negative price or non‑positive quantity rows are separated into adjustments_df.

Anonymous checkouts: rows with missing Customer ID are kept in sales_df for macro revenue but excluded from RFM and cohort models; the audit table logs the missing‑ID revenue share.

Visual Design
sns.set_theme(style="whitegrid", palette="muted"), dpi=140, sns.despine(top=True, right=True).

Action titles (e.g., “Customer Retention Drops Sharply After Month 1 — Onboarding Needed”).

Cohort heatmap with fmt='.0%' and cohort‑size context.

Pareto curve with 80% reference line.

RFM segment side‑by‑side customer vs revenue share.

Order‑value boxplot with Mann‑Whitney p‑value annotation.

Country AOV Dunn post‑hoc heatmap.

Testing
tests/test_pipeline.py covers:

cancellation separation

adjustment filtering

audit table schema

RFM score ranges and segment assignment

cohort index non‑negativity

statistical output schemas

Run with pytest -q.

License
MIT — use freely in client proposals and portfolios.
