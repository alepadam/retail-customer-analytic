# Retail Customer Analytics — RFM Segmentation, Churn Prediction & CLV

[![CI/CD](https://github.com/alepadam/retail-customer-analytic/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/alepadam/retail-customer-analytic/actions/workflows/ci-cd.yml)

**Live dashboard (Linger):** https://alepadam.github.io/retail-customer-analytic/

## Business question

Do macro-economic conditions (UK inflation, GBP/USD) improve churn prediction beyond a customer's own
purchase history — and which customers are actually worth a retention effort?

The project combines the Online Retail II transactions (Dec 2009 – Dec 2011) with UK CPI and GBP/USD
series, builds a leak-free churn model and two customer-value models, and turns them into a ranked
targeting list, a revenue-at-risk estimate and a cost-benefit simulation.

## Key findings

All numbers come from a full run (`python -m retail_analytics.pipeline`) and are saved in
`reports/metrics.json`.

| Question | Answer |
|---|---|
| How well can we predict churn? (no purchase in the next 150 days) | Out-of-time test on 4,305 customers: **ROC-AUC 0.777**, PR-AUC 0.719 (base rate 0.456). The riskiest 10% churned at 81% vs 46% overall (**lift 1.77×**). |
| Best model | Logistic regression on recency, frequency and spend. Random forest and gradient boosting, and extra behavioural features, did not beat it. |
| **Do macro features help?** | **No evidence that they help rank customers.** Adding CPI inflation and GBP/USD changes moved ROC-AUC by between −0.002 and +0.004 across models. They improved probability calibration a little, but that cannot be separated from time and seasonality, because every customer shares the same macro values at a given date. |
| What drives churn risk? | Purchase frequency, then recency, then spend. |
| Value at stake | 4,250 active customers, £7.99M predicted 12-month value; **£1.25M (15.6%) probability-weighted value at risk**. Customers above 0.5 churn probability are 29% of the base but hold only 5.5% of value, so ranking by risk × value matters. |
| Who to call | **Half of the value at risk (£623k) sits with 1,007 customers (24%)** when customers are ranked by their own churn × value. The classic segment rule ("Can't lose them" + "At risk") would cover only 19.7% of it — Call-now customers come from all eight RFM segments. |
| Campaign size (margin, not revenue) | At £5 per contact, 25% success and 35% gross margin (placeholder assumptions): calling the 1,007 Call-now customers nets about £50k; the best list is 4,105 customers for about £88k. Counting revenue instead of margin would claim £290k — about 2.9× too much. |
| CLV model quality | BG/NBD predicted purchases within 4% of actual on a 162-day holdout (6,803 vs 7,104); value −17% (£3.27M vs £3.92M), rank correlation 0.62. |

## Data sources

| Dataset | Source | Notes |
|---|---|---|
| Online Retail II | [UCI ML Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | ~1.07M transaction lines, Dec 2009–Dec 2011, UK-based online retailer |
| UK CPI | [FRED GBRCPIALLMINMEI](https://fred.stlouisfed.org/series/GBRCPIALLMINMEI) | Monthly |
| GBP/USD | [FRED DEXUSUK](https://fred.stlouisfed.org/series/DEXUSUK) | Daily; must cover 2009–2011 (see `data/raw/README.md`) |

Raw data is **not committed** — download it into `data/raw/` using `data/raw/README.md`.

## How to run

Requires Python 3.10–3.13.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                  # makes `retail_analytics` importable from the notebooks

# Put the three files in data/raw/ (see data/raw/README.md), then either:
python -m retail_analytics.pipeline      # everything in one go (about 2 minutes)
# or run the notebooks in order: 01 -> 02 -> 03 -> 04
jupyter notebook

pytest -q                                # tests (synthetic data, no download needed)
```

`Makefile` has the same commands (`make install`, `make pipeline`, `make test`, `make notebooks`).
Use **Python 3.12** (`py -3.12 -m venv .venv` on Windows) — the pinned versions are tested on it.

## Dashboard — Linger

**Live:** https://alepadam.github.io/retail-customer-analytic/ · local copy:
`dashboard/customer_retention_dashboard.html` (open in any browser; data and fonts are embedded, so it
works offline).

A retention briefing for a non-technical reader, with three views:

- **Overview** — the value at risk and who holds it, where it sits across segments, the model's gains
  chart, the Call now / Nudge / Leave alone call list, and a campaign payoff simulator that counts
  margin, not revenue.
- **Call list** — every scored customer with search, filters, sorting, copy and CSV download.
- **Model check** — lift by cut-off, precision/recall/F1/Brier, a calibration table and the checks
  behind the scores.

It is built from `dashboard/template.html` by `python -m retail_analytics.dashboard` (the pipeline runs
it too). Every number comes from `data/processed/` and `reports/metrics.json` — nothing is typed in by
hand. Newer `customer_risk_scores.csv` / `test_set_scores.csv` files can be loaded in the page without
rebuilding. Light and dark themes; works on phones.

## CI/CD

`.github/workflows/ci-cd.yml` runs on GitHub Actions:

| When | What |
|---|---|
| Every push and pull request (CI) | Install the pinned dependencies on Python 3.12 → `ruff` lint → `pytest` → rebuild the dashboard from the committed outputs |
| Push to `main` (CD) | Publish the dashboard to GitHub Pages at the link above |

One-time setup: on GitHub, **Settings → Pages → Build and deployment → Source: GitHub Actions**.

Update flow: run the pipeline locally (it needs the raw data, which is not in the repo), commit the
changed files in `data/processed/`, `reports/` and `dashboard/`, and push — CI checks it and CD
publishes the new dashboard.

## Project structure

```
retail-customer-analytics/
├── README.md, MODEL_CARD.md, LICENSE
├── config.yaml                 # every setting: paths, churn window, CLV horizon, campaign assumptions
├── pyproject.toml              # package definition (pip install -e .)
├── requirements.txt            # exact tested versions
├── Makefile
├── .github/workflows/ci-cd.yml # CI: lint + tests + dashboard build; CD: deploy to GitHub Pages
├── sql/
│   ├── schema.sql              # raw tables, cancellation links, excluded non-product codes
│   └── views.sql               # cleaning rules, customer-month table, RFM
├── src/retail_analytics/
│   ├── config.py               # loads config.yaml
│   ├── db.py                   # build the database: load, de-duplicate, link cancellations, macro, checks
│   ├── features.py             # snapshot features, churn labels, RFM segments, purchase gaps
│   ├── churn.py                # model comparison, time-ordered CV, tuning, evaluation
│   ├── clv.py                  # future-spend model, BG/NBD + Gamma-Gamma with holdout validation
│   ├── business.py             # gains, value at risk, call-list bands, margin-based campaign maths
│   ├── dashboard.py            # builds the Linger dashboard (data + fonts embedded)
│   └── pipeline.py             # end-to-end run (python -m retail_analytics.pipeline)
├── notebooks/
│   ├── 01_data_loading_sql.ipynb   # build the DB, document every cleaning step, data checks
│   ├── 02_eda_stats.ipynb          # EDA, hypothesis tests with effect sizes, churn window
│   ├── 03_modeling.ipynb           # churn models, macro test, CLV models, scoring
│   └── 04_business_impact.ipynb    # gains, value at risk, call list, campaign simulation
├── tests/                      # pytest on small synthetic data
├── data/
│   ├── raw/                    # not committed — see data/raw/README.md
│   └── processed/              # customer_risk_scores.csv, test_set_scores.csv
├── models/                     # churn_model.joblib (rebuilt by the pipeline, not committed)
├── reports/metrics.json        # all headline numbers
└── dashboard/
    ├── customer_retention_dashboard.html   # Linger (built — do not edit by hand)
    ├── template.html                       # page layout, styles and logic
    └── vendor/fonts/                       # Inter + Space Grotesk (SIL Open Font License)
```

## Methodology

1. **Load and clean (`01`, `sql/`, `db.py`).**
   - Guest checkouts (no Customer ID, 22.8% of rows) are dropped. Exact duplicate rows (26,479) are dropped too: the two workbook sheets both contain 1–9 Dec 2010.
   - Each cancellation is linked to the purchase it cancels and that quantity is subtracted. Matching is by same customer, item and price (full or partial), or by a same-day manual credit of exactly the line's value. This removes, for example, two orders of 74,215 and 80,995 units that were cancelled within minutes.
   - Non-product lines (postage, manual entries, fees, test items) are excluded from spend.
   - The macro files must cover every transaction month, or the build stops.
   - Five automated data checks must pass.
2. **EDA (`02`).** Distribution shape, outliers, tests chosen from assumption checks with effect sizes (Kruskal-Wallis with ε², χ² with Cramér's V), PCA, seasonal decomposition. Gaps between purchase days set the churn window: 90% of repeat purchases happen within 148 days, so churn means no purchase in 150 days.
3. **Churn model (`03`, `churn.py`).**
   - Each row is a customer at a monthly snapshot date. Features use only data before the snapshot, and the label uses only the 150 days after it.
   - Macro features (CPI inflation, GBP/USD level and 3-month change) differ between snapshots, which is what makes the macro question testable.
   - Rolling-origin cross-validation only trains on snapshots whose churn window has ended before the validation date.
   - 3 models × 3 feature sets are compared. The winner is tuned, then tested once on a later snapshot that was never used for any choice (out-of-time). It is then refitted on all labelled snapshots and scores every active customer as of 10 Dec 2011.
4. **Customer value (`03`, `clv.py`).**
   - A Poisson gradient-boosting model of spend in the next 150 days, compared with a naive baseline.
   - BG/NBD + Gamma-Gamma, validated on a holdout period before the final fit. The Gamma-Gamma assumption is checked; one-time buyers use their own observed spend; predictions above 20× historical spend would be capped (none needed it).
5. **Business impact (`04`, `business.py`).** Gains and lift on the out-of-time test, value at risk (churn probability × 12-month CLV, both measured from the same date), a call list ranked by expected value at risk (Call now = the top customers holding half of it, Nudge = up to 80%, Leave alone = the rest), and a margin-based net-value curve with a sensitivity table over cost and success-rate assumptions.

## Limitations

- One retailer, two years, 91% UK customers — results may not generalise.
- Churn is defined by inactivity (no purchase in 150 days), not by a cancellation event.
- Only 12 training snapshots in a period of steadily rising inflation: a real macro effect could not be told apart from time and seasonality. Answering the macro question properly needs many more years of data or customer-level exposure (for example, currency for overseas customers).
- The value models under-predict the Q4-heavy test period (future spend −23%, BG/NBD value −17%).
- The campaign figures use placeholder costs, success rates and margin, and assume the offer works equally for everyone. A randomised test and an uplift model are needed before acting at scale.
- On the test date the churn model under-predicted the overall churn rate (40.6% vs 45.6%), so £ at risk is a slight underestimate; the scores are best used for ranking.

## License

MIT — see `LICENSE`. The embedded fonts (Inter, Space Grotesk) are under the SIL Open Font License (`dashboard/vendor/fonts/`).
