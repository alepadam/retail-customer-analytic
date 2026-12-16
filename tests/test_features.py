import numpy as np
import pandas as pd

from retail_analytics.churn import time_cv_splits
from retail_analytics.features import add_rfm_segments, build_panel, customer_features, inter_purchase_gaps, outcome

CFG = {"window_days": 60, "active_lookback_days": 365, "min_history_days": 30, "snapshot_freq": "MS"}


def tx_frame():
    rows = [
        ("A", "1", "2010-01-05"), ("A", "1", "2010-01-05"), ("A", "2", "2010-02-10"), ("A", "3", "2010-05-01"),
        ("B", "4", "2010-01-20"),
        ("C", "5", "2010-02-01"), ("C", "6", "2010-03-15"),
    ]
    df = pd.DataFrame(rows, columns=["customer_id", "invoice", "invoice_date"])
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["stock_code"] = ["x", "y", "x", "x", "z", "z", "x"]
    df["quantity"] = 1
    df["price"] = 10.0
    df["line_total"] = 10.0
    df["country"] = "United Kingdom"
    return df


def test_features_use_only_the_past():
    tx = tx_frame()
    s = pd.Timestamp("2010-03-01")
    before = customer_features(tx, s, 365).set_index("customer_id")
    future = pd.DataFrame([{**tx.iloc[0].to_dict(), "invoice": "99", "invoice_date": pd.Timestamp("2010-03-02"),
                            "line_total": 1e6}])
    after = customer_features(pd.concat([tx, future]), s, 365).set_index("customer_id")
    pd.testing.assert_frame_equal(before, after)
    assert before.loc["A", "frequency"] == 2
    assert before.loc["A", "recency_days"] == (s - pd.Timestamp("2010-02-10")).days
    assert "C" in before.index and before.loc["C", "is_one_time_buyer"] == 1


def test_labels_use_only_the_window():
    tx = tx_frame()
    o = outcome(tx, pd.Timestamp("2010-03-01"), 60).set_index("customer_id")
    assert o.loc["C", "future_orders"] == 1          # bought 2010-03-15
    assert "A" not in o.index                         # next purchase 2010-05-01 is after the window
    panel = build_panel(tx, macro_frame(), [pd.Timestamp("2010-03-01")], CFG).set_index("customer_id")
    assert panel.loc["A", "churned"] == 1 and panel.loc["C", "churned"] == 0


def macro_frame():
    idx = pd.period_range("2008-01", "2011-12", freq="M")
    return pd.DataFrame({"cpi_index": np.linspace(100, 110, len(idx)), "gbp_usd_rate": 1.5}, index=idx)


def test_gaps_are_between_purchase_days_not_lines():
    gaps = inter_purchase_gaps(tx_frame())
    assert (gaps > 0).all()
    assert sorted(gaps.tolist()) == sorted([36, 80, 42])


def test_rfm_segments_handle_ties():
    rfm = pd.DataFrame({"recency_days": [5] * 10, "frequency": [1] * 10, "monetary": range(10)})
    seg = add_rfm_segments(rfm)
    assert seg["segment"].isin(["Champions", "Loyal", "At Risk", "Lost"]).all()
    assert seg[["r_score", "f_score", "m_score"]].min().min() >= 1


def test_time_cv_never_trains_on_overlapping_labels():
    snaps = pd.date_range("2010-01-01", periods=10, freq="MS")
    train = pd.DataFrame({"snapshot": np.repeat(snaps, 3)})
    for tr, va in time_cv_splits(train, window_days=60, n_folds=4):
        v = train["snapshot"].iloc[va].unique()
        assert len(v) == 1
        assert (train["snapshot"].iloc[tr] + pd.Timedelta(days=60) <= v[0]).all()
