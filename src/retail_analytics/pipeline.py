"""
End-to-end pipeline. Run everything with:

    python -m retail_analytics.pipeline            # rebuild DB + all models + dashboard
    python -m retail_analytics.pipeline --skip-db  # reuse the existing data/retail.db

The notebooks call the same functions step by step and add the charts and
commentary; this module is the single source of the numbers.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from . import business, churn, clv
from .config import load_config
from .db import build_database, get_engine
from .features import (
    add_named_segments,
    add_rfm_segments,
    build_panel,
    deployment_date,
    load_macro,
    load_transactions,
    snapshot_dates,
)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass
class Data:
    tx: pd.DataFrame
    macro: pd.DataFrame
    panel: pd.DataFrame          # labelled snapshots (training + test)
    deploy: pd.DataFrame         # unlabelled snapshot at `today`, for scoring
    today: pd.Timestamp
    split: churn.Split


def load_data(engine=None) -> Data:
    cfg = load_config()
    engine = engine or get_engine()
    tx = load_transactions(engine)
    macro = load_macro(engine)
    panel = build_panel(tx, macro, snapshot_dates(tx, cfg.churn), cfg.churn)
    today = deployment_date(tx)
    deploy = build_panel(tx, macro, [today], cfg.churn, with_labels=False)
    split = churn.train_test_snapshots(panel, cfg.churn["window_days"])
    return Data(tx, macro, panel, deploy, today, split)


# ---------------------------------------------------------------------------
# Churn
# ---------------------------------------------------------------------------
@dataclass
class ChurnResult:
    cv: pd.DataFrame
    comparison: pd.DataFrame
    macro_effect: pd.DataFrame
    best_model: str
    best_features: str
    best_params: dict
    tuned_cv_auc: float
    test_metrics: dict
    test_scores: pd.DataFrame
    model: object                      # fitted on training snapshots (evaluated on test)
    deploy_model: object               # refitted on all labelled snapshots
    importance: pd.DataFrame = field(default_factory=pd.DataFrame)


def train_churn(data: Data) -> ChurnResult:
    cfg = load_config().churn
    rs = cfg["random_state"]
    train = data.panel[data.panel["snapshot"].isin(data.split.train_snapshots)].reset_index(drop=True)
    test = data.panel[data.panel["snapshot"] == data.split.test_snapshot].reset_index(drop=True)
    folds = churn.time_cv_splits(train, cfg["window_days"], cfg["cv_folds"])

    cv = churn.compare_models(train, folds, rs)
    comparison = churn.summarise_comparison(cv)
    best = comparison.iloc[0]
    search = churn.tune(train, folds, best["model"], best["features"], cfg["search_iterations"], rs)
    params = search.best_params_

    model = churn.fit_final(train, best["model"], best["features"], params, rs)
    test_metrics, p_test = churn.evaluate(model, test, best["features"])
    test_scores = pd.DataFrame({
        "customer_id": test["customer_id"], "snapshot": test["snapshot"].dt.date,
        "actual_churned": test["churned"], "churn_probability": p_test.round(6),
    })
    importance = churn.feature_effects(model, test, best["features"], rs)

    labelled = data.panel[data.panel["snapshot"] <= data.split.test_snapshot]
    deploy_model = churn.fit_final(labelled, best["model"], best["features"], params, rs)

    return ChurnResult(cv, comparison, churn.macro_effect(cv), best["model"], best["features"],
                       params, float(search.best_score_), test_metrics, test_scores, model,
                       deploy_model, importance)


# ---------------------------------------------------------------------------
# CLV
# ---------------------------------------------------------------------------
@dataclass
class ClvResult:
    spend_test: pd.DataFrame
    spend_metrics: dict
    naive_metrics: dict
    holdout: pd.DataFrame
    holdout_metrics: dict
    clv: pd.DataFrame
    clv_info: dict


def run_clv(data: Data) -> ClvResult:
    cfg = load_config()
    train = data.panel[data.panel["snapshot"].isin(data.split.train_snapshots)]
    test = data.panel[data.panel["snapshot"] == data.split.test_snapshot]
    spend_model = clv.fit_spend_model(train, cfg.churn["random_state"])
    pred = clv.predict_spend(spend_model, test)
    naive = clv.naive_spend(test, cfg.churn["window_days"])
    spend_test = pd.DataFrame({"customer_id": test["customer_id"].values,
                               "actual_spend": test["future_spend"].values,
                               "predicted_spend": pred, "naive_spend": naive})

    holdout, holdout_metrics = clv.holdout_validation(
        data.tx, data.split.test_snapshot, data.tx["invoice_date"].max().normalize(), cfg.clv)
    clv_df, info = clv.predict_clv(data.tx, data.today, cfg.clv)
    return ClvResult(spend_test, clv.spend_metrics(test["future_spend"], pred),
                     clv.spend_metrics(test["future_spend"], naive), holdout, holdout_metrics,
                     clv_df, info)


# ---------------------------------------------------------------------------
# Scoring + business
# ---------------------------------------------------------------------------
def score_customers(data: Data, ch: ChurnResult, cv_result: ClvResult) -> pd.DataFrame:
    """Every active customer as of today: churn probability, CLV, segment, EV at risk."""
    d = data.deploy.copy()
    d["churn_probability"] = ch.deploy_model.predict_proba(d[churn.FEATURE_SETS[ch.best_features]])[:, 1]
    d = add_named_segments(add_rfm_segments(d))
    keep = ["customer_id", "predicted_clv_12mo", "clv_was_capped", "prob_alive", "expected_purchases_12mo"]
    d = d.merge(cv_result.clv[keep], on="customer_id", how="left", validate="one_to_one")
    if d["predicted_clv_12mo"].isna().any():
        raise ValueError("Some scored customers have no CLV estimate.")
    d = business.add_expected_value(d)
    b = load_config().business
    d["move"] = business.assign_moves(d, b["call_now_value_share"], b["nudge_value_share"])
    cols = ["customer_id", "country", "recency_days", "frequency", "monetary", "segment", "segment_detail",
            "churn_probability", "prob_alive", "expected_purchases_12mo", "predicted_clv_12mo",
            "clv_was_capped", "expected_value_at_risk", "move"]
    out = d[cols].copy()
    for c in ["monetary", "predicted_clv_12mo", "expected_value_at_risk"]:
        out[c] = out[c].round(2)
    for c in ["churn_probability", "prob_alive", "expected_purchases_12mo"]:
        out[c] = out[c].round(4)
    return out


def collect_metrics(data: Data, ch: ChurnResult, cv_result: ClvResult, scores: pd.DataFrame) -> dict:
    cfg = load_config()
    b = cfg.business
    gains = business.gains_table(ch.test_scores["actual_churned"], ch.test_scores["churn_probability"])
    risk = business.revenue_at_risk(scores, b["risk_threshold"])
    camp = business.best_campaign(scores, b["retention_cost_per_customer"], b["retention_success_rate"],
                                  b["gross_margin"])
    moves = (scores.groupby("move")
                   .agg(customers=("customer_id", "size"), value_at_risk=("expected_value_at_risk", "sum"))
                   .reindex(business.MOVES).reset_index().to_dict(orient="records"))
    macro = ch.macro_effect.set_index("model").loc[ch.best_model].to_dict() \
        if ch.best_model in set(ch.macro_effect["model"]) else {}
    return {
        "data": {
            "clean_transactions": int(len(data.tx)),
            "customers": int(data.tx["customer_id"].nunique()),
            "first_date": str(data.tx["invoice_date"].min().date()),
            "last_date": str(data.tx["invoice_date"].max().date()),
            "scoring_date": str(data.today.date()),
        },
        "churn": {
            "window_days": cfg.churn["window_days"],
            "panel_rows": int(len(data.panel)),
            "train_snapshots": [str(s.date()) for s in data.split.train_snapshots],
            "test_snapshot": str(data.split.test_snapshot.date()),
            "test_rows": int(len(ch.test_scores)),
            "test_churn_rate": float(ch.test_scores["actual_churned"].mean()),
            "best_model": ch.best_model,
            "best_features": ch.best_features,
            "best_params": {k: (v if not isinstance(v, np.floating | np.integer) else v.item())
                            for k, v in ch.best_params.items()},
            "tuned_cv_roc_auc": ch.tuned_cv_auc,
            "test": ch.test_metrics,
            "top_decile_capture": float(gains["cum_churners_pct"].iloc[0]),
            "top_decile_lift": float(gains["cumulative_lift"].iloc[0]),
            "macro_effect_best_model": macro,
            "comparison": ch.comparison.round(4).to_dict(orient="records"),
        },
        "clv": {
            "spend_model": cv_result.spend_metrics,
            "spend_naive_baseline": cv_result.naive_metrics,
            "bgnbd_holdout": cv_result.holdout_metrics,
            "fit": cv_result.clv_info,
        },
        "business": {
            "scored_customers": int(len(scores)),
            "revenue_at_risk": risk,
            "risk_threshold": b["risk_threshold"],
            "campaign": camp,
            "moves": moves,
        },
    }


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.floating | np.integer):
        return o.item()
    if isinstance(o, float):
        return round(o, 6)
    return o


def save_outputs(ch: ChurnResult, scores: pd.DataFrame, metrics: dict) -> None:
    cfg = load_config()
    processed, models, reports = cfg.path("processed_dir"), cfg.path("models_dir"), cfg.path("reports_dir")
    for p in (processed, models, reports):
        p.mkdir(parents=True, exist_ok=True)
    ch.test_scores.to_csv(processed / "test_set_scores.csv", index=False)
    scores.to_csv(processed / "customer_risk_scores.csv", index=False)
    joblib.dump({"model": ch.deploy_model, "features": churn.FEATURE_SETS[ch.best_features],
                 "model_name": ch.best_model, "feature_set": ch.best_features}, models / "churn_model.joblib")
    (reports / "metrics.json").write_text(json.dumps(_jsonable(metrics), indent=2, default=str),
                                          encoding="utf-8")
    print(f"Saved data/processed/customer_risk_scores.csv ({len(scores):,} rows), "
          f"data/processed/test_set_scores.csv ({len(ch.test_scores):,} rows), "
          f"models/churn_model.joblib and reports/metrics.json")


def main(argv=None) -> None:
    from .dashboard import build_dashboard

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-db", action="store_true", help="reuse the existing data/retail.db")
    args = ap.parse_args(argv)
    t = time.time()

    def step(msg):
        print(f"\n[{time.time() - t:5.0f}s] {msg}")

    engine = get_engine()
    if not args.skip_db:
        step("Building database from data/raw/")
        build_database(engine)
    step("Building snapshot panel")
    data = load_data(engine)
    step(f"Training churn models on {len(data.split.train_snapshots)} snapshots")
    ch = train_churn(data)
    print(f"Best: {ch.best_model} | {ch.best_features} | test ROC-AUC {ch.test_metrics['roc_auc']:.3f}")
    step("Fitting CLV models")
    cv_result = run_clv(data)
    step("Scoring customers and writing outputs")
    scores = score_customers(data, ch, cv_result)
    metrics = collect_metrics(data, ch, cv_result, scores)
    save_outputs(ch, scores, metrics)
    build_dashboard(scores, ch.test_scores, metrics)
    step("Done")


if __name__ == "__main__":
    main()
