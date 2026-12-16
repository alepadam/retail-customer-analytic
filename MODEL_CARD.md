# Model Card — Customer Churn and Value Models

## Purpose

Rank active customers of a UK online gift retailer by the value they are likely to take with them
if they stop buying, so a retention team can decide whom to contact. Not intended for decisions
about individuals beyond marketing contact (e.g. credit, pricing), or for other businesses without
retraining.

## Models

| Model | What it predicts | Algorithm | Features |
|---|---|---|---|
| Churn | Probability of **no purchase in the next 150 days** | Logistic regression (log-transformed, standardised inputs; C = 0.001) | Recency, frequency, total spend before the scoring date |
| Future spend | Spend in the next 150 days | Gradient boosting, Poisson loss | RFM + 8 behavioural features |
| 12-month CLV | Discounted value over the next 12 months | BG/NBD (purchase frequency) + Gamma-Gamma (spend per purchase) | Customer purchase history |

Settings are in `config.yaml`. The fitted churn model is saved to `models/churn_model.joblib`.

## Data

Online Retail II (UCI): 770,447 clean transaction lines from 5,839 customers, 1 Dec 2009 – 9 Dec 2011,
after removing guest checkouts, duplicate rows, cancelled quantities and non-product lines (see
`notebooks/01_data_loading_sql.ipynb`). Macro data from FRED: UK CPI and GBP/USD.

## Training and evaluation

- **Unit:** customer × monthly snapshot (59,841 rows, 17 snapshots). Customers whose last purchase was more than 365 days ago are excluded as already lapsed.
- **Selection:** rolling-origin cross-validation over 12 training snapshots (Mar 2010 – Feb 2011). A model is validated at a snapshot only after training on snapshots whose churn window had already ended.
- **Test:** one later snapshot (1 Jul 2011, 4,305 customers, churn rate 45.6%), used once after all choices were made.

| Churn metric (out-of-time test) | Value |
|---|---|
| ROC-AUC | 0.777 |
| PR-AUC | 0.719 (base rate 0.456) |
| Brier score | 0.195 |
| Churn rate in riskiest 10% | 81% (lift 1.77×) |
| Cross-validation ROC-AUC | 0.766 ± 0.017 |

| Value models (validation) | Value |
|---|---|
| Future spend: MAE / Spearman | £524 / 0.563 (naive baseline £548 / 0.517) |
| Future spend: predicted vs actual total | £2.70M vs £3.50M (−23%) |
| BG/NBD 162-day holdout: predicted vs actual purchases | 6,803 vs 7,104 (−4%) |
| BG/NBD + Gamma-Gamma: predicted vs actual value | £3.27M vs £3.92M (−17%), Spearman 0.62 |

## Known limitations

- **Macro features:** tested and not used. They did not improve ranking (ROC-AUC change −0.002 to +0.004). With one value per snapshot, any effect is confounded with time and seasonality.
- **Calibration drifts with the season.** Cross-validation Brier scores vary between snapshots, because the overall churn rate moves from about 29% to 56% over the year. Probabilities are best used for ranking, with the overall level checked against recent data.
- **Value under-prediction** in a Q4-heavy period (see above). Gamma-Gamma's spend parameter (q = 0.34 < 1) makes the population-average spend undefined, so one-time buyers use their own observed spend.
- **Population:** 91% UK customers. Small countries are poorly represented.
- **Not causal:** a high churn × value score does not mean a retention offer will change the outcome. Use a randomised test before scaling a campaign.

## Monitoring and retraining

Re-run `python -m retail_analytics.pipeline` when new transactions arrive. Compare the test ROC-AUC
and top-decile churn rate with the figures above, and the predicted vs actual churn rate per month. Retrain if
ROC-AUC drops below about 0.72 or the actual churn rate moves more than 10 points away from the
average prediction.
