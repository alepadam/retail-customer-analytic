"""
Customer features, churn labels and RFM segments.

Everything is computed "as of" a snapshot date: features only use
transactions strictly before the snapshot, labels only use transactions in
the window starting at the snapshot. That separation is what keeps the churn
model free of leakage (tests/test_features.py checks it).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .db import query

RFM_COLUMNS = ["recency_days", "frequency", "monetary"]
BEHAVIOUR_COLUMNS = [
    "avg_order_value", "tenure_days", "orders_last_90d", "spend_last_90d",
    "distinct_products", "mean_days_between_orders", "is_one_time_buyer", "is_uk",
]
MACRO_COLUMNS = ["cpi_yoy_pct", "fx_level", "fx_change_3m_pct"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_transactions(engine) -> pd.DataFrame:
    """Clean transaction lines (clean_transactions view) with parsed dates."""
    tx = query(engine, "SELECT invoice, stock_code, quantity, invoice_date, price, customer_id, "
                       "country, line_total FROM clean_transactions")
    tx["invoice_date"] = pd.to_datetime(tx["invoice_date"])
    return tx


def load_macro(engine) -> pd.DataFrame:
    """macro_monthly indexed by month (Period)."""
    m = query(engine, "SELECT year_month, cpi_index, gbp_usd_rate FROM macro_monthly")
    m.index = pd.PeriodIndex(m.pop("year_month"), freq="M")
    return m.sort_index()


def to_invoices(tx: pd.DataFrame) -> pd.DataFrame:
    """One row per invoice: customer, date, value."""
    return (tx.groupby(["customer_id", "invoice"], as_index=False)
              .agg(invoice_date=("invoice_date", "min"), value=("line_total", "sum")))


# ---------------------------------------------------------------------------
# Inter-purchase gaps (sets the churn window)
# ---------------------------------------------------------------------------
def inter_purchase_gaps(tx: pd.DataFrame) -> pd.Series:
    """
    Days between consecutive purchase DAYS of the same customer.

    Gaps are measured between distinct purchase dates, not between invoice
    lines: lines of the same order share a date, and measuring between lines
    (as an earlier version did) makes almost every gap 0 days.
    """
    days = tx[["customer_id", "invoice_date"]].copy()
    days["invoice_date"] = days["invoice_date"].dt.normalize()
    days = days.drop_duplicates().sort_values(["customer_id", "invoice_date"])
    return days.groupby("customer_id")["invoice_date"].diff().dt.days.dropna()


# ---------------------------------------------------------------------------
# Snapshot features and labels
# ---------------------------------------------------------------------------
def snapshot_dates(tx: pd.DataFrame, churn_cfg: dict, labelled: bool = True) -> list[pd.Timestamp]:
    """
    Monthly snapshot dates. With labelled=True, only snapshots whose whole
    churn window lies inside the data (snapshot + window <= last date + 1 day).
    """
    first = tx["invoice_date"].min().normalize() + pd.Timedelta(days=churn_cfg["min_history_days"])
    end = tx["invoice_date"].max().normalize() + pd.Timedelta(days=1)
    if labelled:
        end = end - pd.Timedelta(days=churn_cfg["window_days"])
    return list(pd.date_range(first, end, freq=churn_cfg["snapshot_freq"]))


def deployment_date(tx: pd.DataFrame) -> pd.Timestamp:
    """The day after the last transaction: the 'today' for scoring and CLV."""
    return tx["invoice_date"].max().normalize() + pd.Timedelta(days=1)


def customer_features(tx: pd.DataFrame, snapshot: pd.Timestamp, active_lookback_days: int) -> pd.DataFrame:
    """
    Features per customer from transactions strictly before `snapshot`.
    Only customers whose last purchase is within active_lookback_days are kept.
    """
    hist = tx[tx["invoice_date"] < snapshot]
    if hist.empty:
        return pd.DataFrame(columns=["customer_id", *RFM_COLUMNS, *BEHAVIOUR_COLUMNS])
    inv = to_invoices(hist)
    g = inv.groupby("customer_id")
    f = pd.DataFrame({
        "last_purchase": g["invoice_date"].max(),
        "first_purchase": g["invoice_date"].min(),
        "frequency": g["invoice"].nunique(),
        "monetary": g["value"].sum(),
    })
    f["recency_days"] = (snapshot - f["last_purchase"]).dt.days
    f["tenure_days"] = (snapshot - f["first_purchase"]).dt.days
    f["avg_order_value"] = f["monetary"] / f["frequency"]

    recent = inv[inv["invoice_date"] >= snapshot - pd.Timedelta(days=90)].groupby("customer_id")
    f["orders_last_90d"] = recent["invoice"].nunique()
    f["spend_last_90d"] = recent["value"].sum()
    f[["orders_last_90d", "spend_last_90d"]] = f[["orders_last_90d", "spend_last_90d"]].fillna(0)

    f["distinct_products"] = hist.groupby("customer_id")["stock_code"].nunique()

    days = inv.assign(day=inv["invoice_date"].dt.normalize()).groupby("customer_id")["day"].nunique()
    span = (f["last_purchase"] - f["first_purchase"]).dt.days
    f["is_one_time_buyer"] = (days <= 1).astype(int)
    # For one-day customers there is no gap yet: use tenure (time since that purchase).
    f["mean_days_between_orders"] = np.where(days > 1, span / (days - 1).clip(lower=1), f["tenure_days"])

    country = (hist.groupby(["customer_id", "country"])["invoice"].nunique()
                   .reset_index().sort_values(["customer_id", "invoice"], ascending=[True, False])
                   .drop_duplicates("customer_id").set_index("customer_id")["country"])
    f["country"] = country
    f["is_uk"] = (f["country"] == "United Kingdom").astype(int)

    f = f[f["recency_days"] <= active_lookback_days]
    return f.reset_index()[["customer_id", "country", "last_purchase", *RFM_COLUMNS, *BEHAVIOUR_COLUMNS]]


def macro_features(macro: pd.DataFrame, snapshot: pd.Timestamp) -> dict[str, float]:
    """
    Macro context known at `snapshot`, from the last complete month before it:
    CPI inflation over 12 months, GBP/USD level, and GBP/USD change over 3 months.
    """
    m = snapshot.to_period("M") - 1
    cpi, fx = macro["cpi_index"], macro["gbp_usd_rate"]
    return {
        "cpi_yoy_pct": 100 * (cpi[m] / cpi[m - 12] - 1),
        "fx_level": fx[m],
        "fx_change_3m_pct": 100 * (fx[m] / fx[m - 3] - 1),
    }


def outcome(tx: pd.DataFrame, snapshot: pd.Timestamp, window_days: int) -> pd.DataFrame:
    """Per customer, what happens in [snapshot, snapshot + window): orders and spend."""
    end = snapshot + pd.Timedelta(days=window_days)
    fut = tx[(tx["invoice_date"] >= snapshot) & (tx["invoice_date"] < end)]
    g = fut.groupby("customer_id")
    return pd.DataFrame({"future_orders": g["invoice"].nunique(),
                         "future_spend": g["line_total"].sum()}).reset_index()


def build_panel(tx: pd.DataFrame, macro: pd.DataFrame, snapshots: list[pd.Timestamp],
                churn_cfg: dict, with_labels: bool = True) -> pd.DataFrame:
    """
    One row per (snapshot, active customer): features, macro context and,
    with_labels=True, the outcome over the churn window:
      churned      = 1 if the customer makes no purchase in the window
      future_spend = spend in the window (target for the spend model)
    """
    frames = []
    for s in snapshots:
        f = customer_features(tx, s, churn_cfg["active_lookback_days"])
        if f.empty:
            continue
        f.insert(0, "snapshot", s)
        for k, v in macro_features(macro, s).items():
            f[k] = v
        if with_labels:
            o = outcome(tx, s, churn_cfg["window_days"])
            f = f.merge(o, on="customer_id", how="left")
            f[["future_orders", "future_spend"]] = f[["future_orders", "future_spend"]].fillna(0)
            f["churned"] = (f["future_orders"] == 0).astype(int)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# RFM segments
# ---------------------------------------------------------------------------
SEGMENT_ORDER = ["Champions", "Loyal", "At Risk", "Lost"]


def add_rfm_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Add quintile R, F, M scores (1-5) and a segment label to a frame with
    recency_days, frequency and monetary.

    Scores are taken on ranks, so ties (very common: many customers have
    frequency 1 or the same recency) can't produce duplicate bin edges.
    Recency is reversed: a smaller gap scores higher.
    """
    df = rfm.copy()
    df["r_score"] = pd.qcut((-df["recency_days"]).rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    df["f_score"] = pd.qcut(df["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    df["m_score"] = pd.qcut(df["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    df["rfm_score"] = df["r_score"] + df["f_score"] + df["m_score"]
    df["segment"] = pd.cut(df["rfm_score"], bins=[0, 6, 9, 12, 15], labels=SEGMENT_ORDER[::-1]).astype(str)
    return df


# Named RFM segments (finer than the four above), from the recency and frequency scores.
# Every (r_score, f_score) pair maps to exactly one name.
NAMED_SEGMENTS = ["Champions", "Loyal customers", "Potential loyalists", "Need attention",
                  "Can't lose them", "At risk", "Hibernating", "Lost"]


def named_segment(r: int, f: int) -> str:
    """
    R and F scores (1-5) -> segment name.

      R 5,   F 4-5  Champions            R 3-4, F 4-5  Loyal customers
      R 4-5, F 1-3  Potential loyalists  R 3,   F 1-3  Need attention
      R 1-2, F 5    Can't lose them      R 1-2, F 3-4  At risk
      R 2,   F 1-2  Hibernating          R 1,   F 1-2  Lost
    """
    if r == 5 and f >= 4:
        return "Champions"
    if r in (3, 4) and f >= 4:
        return "Loyal customers"
    if r >= 4:
        return "Potential loyalists"
    if r == 3:
        return "Need attention"
    if f == 5:
        return "Can't lose them"
    if f >= 3:
        return "At risk"
    return "Hibernating" if r == 2 else "Lost"


def add_named_segments(scored: pd.DataFrame) -> pd.DataFrame:
    """Add `segment_detail` (named segment) to a frame from add_rfm_segments()."""
    out = scored.copy()
    out["segment_detail"] = [named_segment(r, f) for r, f in zip(out["r_score"], out["f_score"], strict=True)]
    return out
