"""Turn churn probabilities and CLV into decisions: gains, revenue at risk,
targeting list and a cost-benefit simulation."""
from __future__ import annotations

import numpy as np
import pandas as pd


def gains_table(actual, proba, n_bins: int = 10) -> pd.DataFrame:
    """Cumulative share of churners captured when contacting the top-k riskiest deciles."""
    df = pd.DataFrame({"actual": np.asarray(actual), "p": np.asarray(proba)})
    df = df.sort_values("p", ascending=False, kind="stable").reset_index(drop=True)
    df["decile"] = pd.qcut(df.index, n_bins, labels=False) + 1
    g = df.groupby("decile").agg(customers=("actual", "size"), churners=("actual", "sum"),
                                 avg_predicted=("p", "mean")).reset_index()
    g["churn_rate"] = g["churners"] / g["customers"]
    g["cum_customers_pct"] = g["customers"].cumsum() / g["customers"].sum()
    g["cum_churners_pct"] = g["churners"].cumsum() / g["churners"].sum()
    g["cumulative_lift"] = g["cum_churners_pct"] / g["cum_customers_pct"]
    return g


def add_expected_value(scores: pd.DataFrame) -> pd.DataFrame:
    """expected_value_at_risk = churn probability x predicted 12-month value."""
    out = scores.copy()
    out["expected_value_at_risk"] = out["churn_probability"] * out["predicted_clv_12mo"]
    return out.sort_values("expected_value_at_risk", ascending=False).reset_index(drop=True)


def revenue_at_risk(scores: pd.DataFrame, threshold: float) -> dict[str, float]:
    at_risk = scores["churn_probability"] >= threshold
    total = scores["predicted_clv_12mo"].sum()
    return {
        "customers": len(scores),
        "at_risk_customers": int(at_risk.sum()),
        "total_value": total,
        "value_at_threshold": scores.loc[at_risk, "predicted_clv_12mo"].sum(),
        "expected_value_at_risk": (scores["churn_probability"] * scores["predicted_clv_12mo"]).sum(),
    }


def net_value_curve(ranked: pd.DataFrame, cost: float, success_rate: float, margin: float = 1.0) -> pd.DataFrame:
    """
    Net expected value of contacting the top-k customers (ranked by expected
    value at risk), for every k:

        success_rate x gross margin x sum(EV at risk of the top k) - cost x k

    Counting margin, not revenue: keeping a customer earns the profit on their
    spend, not the whole spend. margin=1.0 gives the revenue view.
    """
    ev = ranked["expected_value_at_risk"].to_numpy()
    k = np.arange(len(ev) + 1)
    benefit = np.concatenate([[0.0], np.cumsum(ev)]) * success_rate * margin
    return pd.DataFrame({"contacted": k, "net_value": benefit - cost * k})


def best_campaign(ranked: pd.DataFrame, cost: float, success_rate: float, margin: float = 1.0) -> dict[str, float]:
    curve = net_value_curve(ranked, cost, success_rate, margin)
    best = curve.loc[curve["net_value"].idxmax()]
    return {"cost": cost, "success_rate": success_rate, "margin": margin, "contacted": int(best["contacted"]),
            "net_value": float(best["net_value"]),
            "net_value_if_everyone": float(curve["net_value"].iloc[-1])}


def sensitivity(ranked: pd.DataFrame, costs, success_rates, margin: float = 1.0) -> pd.DataFrame:
    """Best campaign size and net value for every cost x success-rate pair."""
    return pd.DataFrame([best_campaign(ranked, c, s, margin) for c in costs for s in success_rates])


MOVES = ["Call now", "Nudge", "Leave alone"]


def assign_moves(ranked: pd.DataFrame, call_now_share: float, nudge_share: float) -> pd.Series:
    """
    Call-list band per customer, from their own expected value at risk.

    Customers are ranked by expected value at risk. "Call now" is the smallest
    top group that together holds call_now_share of all value at risk; "Nudge"
    continues until nudge_share; "Leave alone" is the rest. Ranking by each
    customer's own value at risk, rather than by RFM segment, is deliberate:
    on this data the segment rule ("Can't lose them" + "At risk") covers only
    about a fifth of the value at risk.
    """
    r = ranked.sort_values("expected_value_at_risk", ascending=False)
    before = (r["expected_value_at_risk"].cumsum() - r["expected_value_at_risk"]) / r["expected_value_at_risk"].sum()
    band = np.where(before < call_now_share, "Call now", np.where(before < nudge_share, "Nudge", "Leave alone"))
    return pd.Series(band, index=r.index).reindex(ranked.index)


def segment_summary(scores: pd.DataFrame) -> pd.DataFrame:
    return (scores.groupby("segment")
                  .agg(customers=("customer_id", "size"),
                       avg_churn_probability=("churn_probability", "mean"),
                       total_predicted_clv=("predicted_clv_12mo", "sum"),
                       expected_value_at_risk=("expected_value_at_risk", "sum"))
                  .sort_values("total_predicted_clv", ascending=False)
                  .reset_index())


SEGMENT_ACTIONS = {
    "Champions": "Protect, don't discount: loyalty perks, early access, referral incentives.",
    "Loyal": "Nurture toward Champion: cross-sell and moderate incentives.",
    "At Risk": "Main retention pool: contact the highest expected-value-at-risk customers first.",
    "Lost": "Low-cost win-back only (one reactivation email); don't spend heavily.",
}
