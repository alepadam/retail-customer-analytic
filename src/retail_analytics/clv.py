"""
Customer value models.

1. Future-spend model: predicts each active customer's spend in the next churn
   window from the same snapshot features as the churn model (a supervised
   CLV-style model, judged on the same untouched test snapshot).
2. BG/NBD + Gamma-Gamma: the standard probabilistic CLV model. Validated by
   fitting on data before the test snapshot and comparing its predictions with
   what customers actually did afterwards; then refitted on all data to
   predict 12-month value from today.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import calibration_and_holdout_data, summary_data_from_transaction_data
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from .features import BEHAVIOUR_COLUMNS, RFM_COLUMNS

SPEND_FEATURES = RFM_COLUMNS + BEHAVIOUR_COLUMNS


# ---------------------------------------------------------------------------
# 1. Future-spend regression
# ---------------------------------------------------------------------------
def fit_spend_model(train: pd.DataFrame, random_state: int = 42) -> HistGradientBoostingRegressor:
    """
    Gradient boosting with a Poisson loss on future spend.

    Spend is non-negative, heavily right-skewed and zero for every churner.
    A Poisson loss models the expected (mean) spend directly. Training on
    log1p(spend) instead and converting back predicts something closer to the
    median: on this data it under-predicted total test-period spend by about two thirds.
    """
    model = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=300,
                                          min_samples_leaf=50, random_state=random_state)
    return model.fit(train[SPEND_FEATURES], train["future_spend"])


def predict_spend(model, data: pd.DataFrame) -> np.ndarray:
    return model.predict(data[SPEND_FEATURES]).clip(min=0)


def naive_spend(data: pd.DataFrame, window_days: int) -> np.ndarray:
    """Baseline: the customer's last-90-day spend rate continued over the window."""
    return data["spend_last_90d"].to_numpy() * window_days / 90


def spend_metrics(actual, predicted) -> dict[str, float]:
    """Error in GBP plus ranking quality (what targeting actually needs)."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    top = np.argsort(-predicted)[: max(1, len(predicted) // 10)]
    return {
        "mae_gbp": mean_absolute_error(actual, predicted),
        "total_actual_gbp": actual.sum(),
        "total_predicted_gbp": predicted.sum(),
        "spearman": spearmanr(actual, predicted).statistic,
        "top_decile_revenue_share": actual[top].sum() / actual.sum(),
    }


# ---------------------------------------------------------------------------
# 2. BG/NBD + Gamma-Gamma
# ---------------------------------------------------------------------------
def daily_transactions(tx: pd.DataFrame) -> pd.DataFrame:
    """One row per customer per purchase day with that day's spend."""
    d = tx.assign(day=tx["invoice_date"].dt.normalize())
    return d.groupby(["customer_id", "day"], as_index=False)["line_total"].sum()


def fit_bgnbd(summary: pd.DataFrame, penalizer: float) -> BetaGeoFitter:
    return BetaGeoFitter(penalizer_coef=penalizer).fit(summary["frequency"], summary["recency"], summary["T"])


def fit_gamma_gamma(summary: pd.DataFrame, penalizer: float) -> GammaGammaFitter:
    repeat = summary[summary["frequency"] > 0]
    return GammaGammaFitter(penalizer_coef=penalizer).fit(repeat["frequency"], repeat["monetary_value"])


def expected_avg_spend(ggf: GammaGammaFitter, frequency: pd.Series, monetary_value: pd.Series,
                       observed_avg_spend: pd.Series) -> pd.Series:
    """
    Expected spend per purchase day.

    Repeat customers: the Gamma-Gamma estimate. One-time buyers (frequency 0):
    their own observed spend on their one purchase day. The Gamma-Gamma
    "population average" for them is p*v/(q-1), which is only defined when
    q > 1; on this data q is about 0.34 (a very heavy tail of big spenders),
    so that formula returns a negative number and would give these customers
    a negative CLV.
    """
    est = ggf.conditional_expected_average_profit(frequency, monetary_value)
    return est.where(frequency > 0, observed_avg_spend)


def gamma_gamma_assumption(summary: pd.DataFrame) -> float:
    """Gamma-Gamma assumes spend per purchase is independent of purchase frequency.
    Returns their correlation among repeat customers (close to 0 is good)."""
    repeat = summary[summary["frequency"] > 0]
    return float(repeat[["frequency", "monetary_value"]].corr().iloc[0, 1])


def holdout_validation(tx: pd.DataFrame, calibration_end: pd.Timestamp, observation_end: pd.Timestamp,
                       clv_cfg: dict) -> tuple[pd.DataFrame, dict]:
    """
    Fit BG/NBD + Gamma-Gamma on data before calibration_end and compare with
    what each customer actually did between calibration_end and observation_end.
    """
    daily = daily_transactions(tx)
    ch = calibration_and_holdout_data(
        daily, "customer_id", "day",
        calibration_period_end=calibration_end - pd.Timedelta(days=1),
        observation_period_end=observation_end, freq="D", monetary_value_col="line_total",
    )
    cal = ch.rename(columns={"frequency_cal": "frequency", "recency_cal": "recency",
                             "T_cal": "T", "monetary_value_cal": "monetary_value"})
    bgf = fit_bgnbd(cal, clv_cfg["bgnbd_penalizer"])
    duration = int(ch["duration_holdout"].iloc[0])
    ch["predicted_purchases"] = bgf.conditional_expected_number_of_purchases_up_to_time(
        duration, cal["frequency"], cal["recency"], cal["T"])

    ggf = fit_gamma_gamma(cal, clv_cfg["gamma_gamma_penalizer"])
    before = daily[daily["day"] < calibration_end].groupby("customer_id")["line_total"].mean()
    ch["predicted_avg_spend"] = expected_avg_spend(ggf, cal["frequency"], cal["monetary_value"],
                                                   before.reindex(ch.index))
    ch["predicted_value"] = ch["predicted_purchases"] * ch["predicted_avg_spend"]
    ch["actual_value"] = ch["frequency_holdout"] * ch["monetary_value_holdout"]

    m = {
        "holdout_days": duration,
        "customers": len(ch),
        "actual_purchases": ch["frequency_holdout"].sum(),
        "predicted_purchases": ch["predicted_purchases"].sum(),
        "purchases_mae": mean_absolute_error(ch["frequency_holdout"], ch["predicted_purchases"]),
        "purchases_spearman": spearmanr(ch["frequency_holdout"], ch["predicted_purchases"]).statistic,
        "actual_value_gbp": ch["actual_value"].sum(),
        "predicted_value_gbp": ch["predicted_value"].sum(),
        "value_spearman": spearmanr(ch["actual_value"], ch["predicted_value"]).statistic,
    }
    return ch, m


def _discounted_clv(bgf: BetaGeoFitter, s: pd.DataFrame, avg_spend: pd.Series,
                    months: int, monthly_discount: float) -> pd.Series:
    """
    Sum over months of (expected purchase days in that month x expected spend
    per purchase day), discounted monthly. Same calculation as lifetimes'
    customer_lifetime_value(freq="D"), but with avg_spend passed in so
    one-time buyers can use their own observed spend.
    """
    total = pd.Series(0.0, index=s.index)
    prev = 0.0
    for i in range(1, months + 1):
        cum = bgf.predict(30 * i, s["frequency"], s["recency"], s["T"])
        total += (cum - prev) * avg_spend / (1 + monthly_discount) ** i
        prev = cum
    return total


def predict_clv(tx: pd.DataFrame, today: pd.Timestamp, clv_cfg: dict) -> tuple[pd.DataFrame, dict]:
    """
    Fit on all data up to `today` and predict each customer's value over the
    next clv_cfg['horizon_months'] months (discounted).

    - One-time buyers (no repeat purchase yet) get their own observed spend per
      purchase day (see expected_avg_spend), instead of being left blank or 0.
    - Predictions above cap_multiple_of_history x the customer's total
      historical spend are capped and flagged (clv_was_capped).
    """
    daily = daily_transactions(tx)
    summary = summary_data_from_transaction_data(
        daily, "customer_id", "day", monetary_value_col="line_total",
        observation_period_end=today - pd.Timedelta(days=1), freq="D")
    bgf = fit_bgnbd(summary, clv_cfg["bgnbd_penalizer"])
    ggf = fit_gamma_gamma(summary, clv_cfg["gamma_gamma_penalizer"])

    out = summary.copy()
    out["expected_purchases_12mo"] = bgf.conditional_expected_number_of_purchases_up_to_time(
        30 * clv_cfg["horizon_months"], out["frequency"], out["recency"], out["T"])
    out["prob_alive"] = bgf.conditional_probability_alive(out["frequency"], out["recency"], out["T"])
    observed = daily.groupby("customer_id")["line_total"].mean().reindex(out.index)
    out["expected_avg_spend"] = expected_avg_spend(ggf, out["frequency"], out["monetary_value"], observed)
    out["predicted_clv_12mo_raw"] = _discounted_clv(bgf, out, out["expected_avg_spend"],
                                                    clv_cfg["horizon_months"], clv_cfg["monthly_discount_rate"])

    if (out["predicted_clv_12mo_raw"] < 0).any():
        raise ValueError("Negative CLV predictions — check the Gamma-Gamma fit.")

    history = daily.groupby("customer_id")["line_total"].sum()
    out["historical_spend"] = history
    cap = clv_cfg["cap_multiple_of_history"] * out["historical_spend"]
    out["clv_was_capped"] = out["predicted_clv_12mo_raw"] > cap
    out["predicted_clv_12mo"] = np.minimum(out["predicted_clv_12mo_raw"], cap)

    info = {
        "customers": len(out),
        "repeat_customers": int((out["frequency"] > 0).sum()),
        "gamma_gamma_corr_frequency_spend": gamma_gamma_assumption(summary),
        "capped_customers": int(out["clv_was_capped"].sum()),
        "bgnbd_params": {k: float(v) for k, v in bgf.params_.items()},
        "gamma_gamma_params": {k: float(v) for k, v in ggf.params_.items()},
    }
    return out.reset_index(), info
