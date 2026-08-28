# Retail Customer Analytics — RFM Segmentation, CLV & Churn Prediction

## Business question

Does macro-economic pressure (inflation, currency strength) meaningfully improve
churn and customer-lifetime-value predictions over RFM (Recency/Frequency/Monetary)
features alone — and, more importantly, is any of this worth acting on?

This project combines a transactional e-commerce dataset with macro-economic time
series to test whether external economic signals add predictive value to standard
customer analytics, then goes a step further: turning the model's output into a
revenue-at-risk estimate, a ranked retention-targeting list, and a cost-benefit
simulation of whether a retention campaign is actually worth running.

## Data sources

| Dataset | Source | Notes |
|---|---|---|
| Online Retail II | [UCI ML Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | ~1.07M transactions, Dec 2009–Dec 2011, UK-based online retailer |
| UK CPI (inflation index) | [ONS](https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/d7bt/mm23) or [FRED](https://fred.stlouisfed.org/series/GBRCPIALLMINMEI) | Monthly |
| GBP/USD exchange rate | [FRED](https://fred.stlouisfed.org/series/DEXUSUK) | Monthly |

Raw data is **not committed to this repo** (see `data/raw/README.md`) — download it
yourself using the links above and drop the files in `data/raw/`.

## Dashboard

`dashboard/customer_retention_dashboard.html` is a standalone, no-code dashboard
for a non-technical viewer — open it directly in any browser, no setup required.
It shows revenue-at-risk, a segment breakdown, a gains/lift chart validating the
model, an interactive cost-benefit simulator, and a sortable retention-targeting
list. Data is baked in as a point-in-time snapshot; use the upload buttons at the
top to refresh it with a newer `customer_risk_scores.csv` / `test_set_scores.csv`
export (from `04_business_impact.ipynb`) without needing to rebuild the file.

Note: GitHub only shows this file's raw source when viewed on the repo page — it
has to be downloaded and opened locally (or viewed via a service like htmlpreview)
to see it actually render.

## Project structure

```
retail-customer-analytics/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── dashboard/
│   └── customer_retention_dashboard.html   # standalone, no-code business dashboard
├── data/
│   ├── raw/            # gitignored — download instructions in data/raw/README.md
│   └── processed/      # model outputs (customer_risk_scores.csv, test_set_scores.csv)
├── sql/
│   ├── schema.sql      # raw table definitions
│   └── views.sql       # cleaning + feature views (RFM, customer_monthly, etc.)
├── notebooks/
│   ├── 01_data_loading_sql.ipynb    # load raw data, build SQLite DB, run SQL views
│   ├── 02_eda_stats.ipynb           # EDA: univariate/bivariate/multivariate analysis, hypothesis tests
│   ├── 03_modeling.ipynb            # churn classification + CLV regression, SHAP, persists scored data
│   └── 04_business_impact.ipynb     # gains/lift validation, revenue-at-risk, targeting list, cost-benefit simulation
└── src/
    ├── db.py           # DB connection + loading helpers
    └── features.py     # feature engineering helpers reused across notebooks
```

## How to run

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 1. Download the datasets (see table above) into data/raw/
# 2. Run notebooks in order: 01 -> 02 -> 03 -> 04
jupyter notebook
```

The pipeline builds a local SQLite database (`data/retail.db`, gitignored) — no
external database server required. See `sql/schema.sql` and `sql/views.sql` for
the exact SQL used to clean and aggregate the data.

## Methodology summary

1. **Load** raw Online Retail II sheets + macro CSVs into SQLite (`01`). Rows with
   no Customer ID (anonymous/guest checkouts — a real, expected feature of this
   dataset) are dropped at load time, not silently merged into a bogus customer.
2. **Clean & feature-engineer in SQL**: filter invalid rows, aggregate to
   customer-month level, compute RFM via window functions, join macro indicators
   by year-month (`sql/views.sql`).
3. **EDA & statistics in Python**: univariate/bivariate/multivariate analysis,
   outlier detection, properly-chosen hypothesis tests (with assumption checks
   and effect sizes, not just p-values) on spend vs. country and macro
   indicators, time-series decomposition (`02`).
4. **Modeling**: a leakage-free time-based train/observe split (features computed
   only from data knowable before a cutoff date, churn labeled from what happens
   after it), cross-validated churn classification (Logistic Regression vs.
   Random Forest, RFM-only vs. RFM+macro), hyperparameter tuning, SHAP
   explainability, and CLV via both a regression baseline and a BG/NBD +
   Gamma-Gamma probabilistic model (`03`).
5. **Business impact**: a gains/lift chart validating the model on held-out data,
   revenue-at-risk quantification, a ranked retention-targeting list (by expected
   value at risk, not risk alone), and an expected-value cost-benefit simulation
   to determine whether — and how much — retention spend is actually worth it
   (`04`).

## Findings

_To be filled in with the real numbers from a full `01→04` run:_
- RFM-only vs. RFM+macro churn model comparison (Section 3 of `03`)
- Top-decile gains/lift capture rate (Section 1 of `04`)
- Revenue at risk, $ and % of total predicted value (Section 2 of `04`)
- Recommended retention campaign size and its net expected value (Section 4 of `04`)

## Limitations

- Single retailer, ~2-year window, mostly UK customers — findings may not
  generalize to other markets or business models.
- Churn is defined heuristically (inactivity threshold), not from a contractual
  cancellation event.
- The probabilistic CLV model (BG/NBD + Gamma-Gamma) is numerically unstable for
  customers with very few transactions or low spend variance — predictions for
  a small number of such customers are capped at 20x their historical spend
  (flagged in the dashboard) rather than left as unrealistic outliers.
- The cost-benefit simulation in `04` uses illustrative cost/success-rate
  assumptions — swap in real campaign economics once known.

## License

MIT — see `LICENSE`.
