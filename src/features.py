"""
Feature engineering helpers that sit downstream of the SQL views —
exploratory / model-specific logic that's easier to iterate on in pandas
than to keep migrating in SQL (see README methodology note).
"""
import numpy as np
import pandas as pd


def add_rfm_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Add quintile-based R, F, M scores and a combined segment label to an
    RFM dataframe with columns: recency_days, frequency, monetary.
    """
    df = rfm.copy()

    # Recency: lower is better, so reverse the quintile scoring.
    df["r_score"] = pd.qcut(df["recency_days"], 5, labels=[5, 4, 3, 2, 1])
    df["f_score"] = pd.qcut(df["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    df["m_score"] = pd.qcut(df["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])

    df["rfm_score"] = (
        df["r_score"].astype(int) + df["f_score"].astype(int) + df["m_score"].astype(int)
    )

    def label_segment(score: int) -> str:
        if score >= 13:
            return "Champions"
        elif score >= 10:
            return "Loyal"
        elif score >= 7:
            return "At Risk"
        else:
            return "Lost"

    df["segment"] = df["rfm_score"].apply(label_segment)
    return df


def define_churn_label(customer_monthly: pd.DataFrame, inactivity_days: int = 90) -> pd.DataFrame:
    """
    Label a customer as churned if their gap since last purchase (as of the
    dataset's max date) exceeds `inactivity_days`. Threshold should be picked
    based on the observed inter-purchase time distribution (see notebook 02).
    """
    df = customer_monthly.copy()
    last_date = pd.to_datetime(df["year_month"], format="%Y-%m").max()
    df["last_purchase"] = pd.to_datetime(df["year_month"], format="%Y-%m")
    latest_per_customer = df.groupby("customer_id")["last_purchase"].max().reset_index()
    latest_per_customer["days_since_last"] = (last_date - latest_per_customer["last_purchase"]).dt.days
    latest_per_customer["churned"] = (latest_per_customer["days_since_last"] > inactivity_days).astype(int)
    return latest_per_customer[["customer_id", "days_since_last", "churned"]]
