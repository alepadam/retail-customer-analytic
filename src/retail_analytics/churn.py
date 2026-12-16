"""
Churn model: compare models and feature sets with time-ordered cross-validation,
tune the winner, test it once on a later, untouched snapshot, then refit on
all labelled data and score every active customer as of today.

Design (why it is leak-free):
- Every row is (snapshot date, customer). Features use only data before the
  snapshot; the label uses only the churn window after it.
- A model validated at snapshot v is trained only on snapshots whose churn
  window has fully ended by v (snapshot + window <= v), so no label it learns
  from overlaps the period it is judged on.
- The test snapshot is the last labelled one; it is used once, after all
  choices (feature set, model, hyperparameters) are made.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .features import BEHAVIOUR_COLUMNS, MACRO_COLUMNS, RFM_COLUMNS

FEATURE_SETS = {
    "RFM": RFM_COLUMNS,
    "RFM + behaviour": RFM_COLUMNS + BEHAVIOUR_COLUMNS,
    "RFM + behaviour + macro": RFM_COLUMNS + BEHAVIOUR_COLUMNS + MACRO_COLUMNS,
}
# Right-skewed, non-negative columns: log-transformed for the linear model.
SKEWED = {"recency_days", "frequency", "monetary", "avg_order_value", "tenure_days",
          "orders_last_90d", "spend_last_90d", "distinct_products", "mean_days_between_orders"}

PARAM_SPACES = {
    "Logistic Regression": {"clf__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    "Random Forest": {
        "clf__n_estimators": [200, 400],
        "clf__max_depth": [6, 10, 16, None],
        "clf__min_samples_leaf": [5, 20, 50, 100],
        "clf__max_features": ["sqrt", 0.5, None],
    },
    "Gradient Boosting": {
        "clf__learning_rate": [0.02, 0.05, 0.1],
        "clf__max_iter": [150, 300, 500],
        "clf__max_leaf_nodes": [15, 31, 63],
        "clf__min_samples_leaf": [20, 50, 100],
        "clf__l2_regularization": [0.0, 0.1, 1.0],
    },
}


def make_model(name: str, columns: list[str], random_state: int = 42) -> Pipeline:
    """A fresh, unfitted pipeline for model `name` on `columns`."""
    if name == "Logistic Regression":
        log_cols = [c for c in columns if c in SKEWED]
        other = [c for c in columns if c not in SKEWED]
        pre = ColumnTransformer([
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), log_cols),
            ("raw", "passthrough", other),
        ])
        return Pipeline([("pre", pre), ("scale", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=2000))])
    if name == "Random Forest":
        return Pipeline([("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                        n_jobs=-1, random_state=random_state))])
    if name == "Gradient Boosting":
        return Pipeline([("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                                                random_state=random_state))])
    raise ValueError(f"Unknown model: {name}")


MODELS = list(PARAM_SPACES)


@dataclass
class Split:
    train_snapshots: list[pd.Timestamp]
    test_snapshot: pd.Timestamp


def train_test_snapshots(panel: pd.DataFrame, window_days: int) -> Split:
    """Test = last labelled snapshot; train = snapshots whose window ends by then."""
    snaps = sorted(panel["snapshot"].unique())
    test = snaps[-1]
    train = [s for s in snaps if s + pd.Timedelta(days=window_days) <= test]
    return Split(train_snapshots=train, test_snapshot=test)


def time_cv_splits(train: pd.DataFrame, window_days: int, n_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Rolling-origin folds over the training panel. For each of the last
    n_folds snapshots v: validate on rows at v, train on rows whose snapshot
    + window <= v. Index positions refer to `train` as passed in.
    """
    snaps = np.array(sorted(train["snapshot"].unique()))
    s = train["snapshot"].to_numpy()
    folds = []
    for v in snaps[-n_folds:]:
        tr = np.where(s + np.timedelta64(window_days, "D") <= v)[0]
        va = np.where(s == v)[0]
        if len(tr) and len(va):
            folds.append((tr, va))
    return folds


def _scores(y, p) -> dict[str, float]:
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p)}


def compare_models(train: pd.DataFrame, folds, random_state: int = 42) -> pd.DataFrame:
    """Per-fold scores for every model x feature set (default hyperparameters)."""
    rows = []
    y = train["churned"].to_numpy()
    for set_name, cols in FEATURE_SETS.items():
        X = train[cols]
        for model_name in MODELS:
            for i, (tr, va) in enumerate(folds):
                m = make_model(model_name, cols, random_state).fit(X.iloc[tr], y[tr])
                p = m.predict_proba(X.iloc[va])[:, 1]
                rows.append({"model": model_name, "features": set_name, "fold": i,
                             "val_snapshot": train["snapshot"].iloc[va[0]].date(), **_scores(y[va], p)})
    return pd.DataFrame(rows)


def summarise_comparison(cv: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over folds, best first."""
    out = (cv.groupby(["model", "features"])[["roc_auc", "pr_auc", "brier"]]
             .agg(["mean", "std"]).sort_values(("roc_auc", "mean"), ascending=False))
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()


def macro_effect(cv: pd.DataFrame) -> pd.DataFrame:
    """
    Paired, per-fold change in ROC-AUC from adding macro features to
    RFM + behaviour, for each model. Positive = macro helped.
    """
    base = cv[cv["features"] == "RFM + behaviour"].set_index(["model", "fold"])["roc_auc"]
    mac = cv[cv["features"] == "RFM + behaviour + macro"].set_index(["model", "fold"])["roc_auc"]
    d = (mac - base).rename("delta").reset_index()
    return (d.groupby("model")["delta"]
             .agg(mean_change="mean", std_change="std", min_change="min", max_change="max",
                  folds_improved=lambda x: int((x > 0).sum()), folds="size")
             .reset_index())


def tune(train: pd.DataFrame, folds, model_name: str, set_name: str,
         n_iter: int, random_state: int = 42) -> RandomizedSearchCV:
    """Randomised search over PARAM_SPACES[model_name], scored on the time folds."""
    cols = FEATURE_SETS[set_name]
    space = PARAM_SPACES[model_name]
    n_combos = int(np.prod([len(v) for v in space.values()]))
    search = RandomizedSearchCV(make_model(model_name, cols, random_state), space,
                                n_iter=min(n_iter, n_combos), cv=folds, scoring="roc_auc",
                                random_state=random_state, n_jobs=1, refit=False)
    search.fit(train[cols], train["churned"])
    return search


def fit_final(data: pd.DataFrame, model_name: str, set_name: str, params: dict,
              random_state: int = 42) -> Pipeline:
    cols = FEATURE_SETS[set_name]
    model = clone(make_model(model_name, cols, random_state)).set_params(**params)
    return model.fit(data[cols], data["churned"])


def evaluate(model: Pipeline, data: pd.DataFrame, set_name: str) -> tuple[dict, np.ndarray]:
    p = model.predict_proba(data[FEATURE_SETS[set_name]])[:, 1]
    return _scores(data["churned"], p), p


def feature_effects(model: Pipeline, data: pd.DataFrame, set_name: str,
                    random_state: int = 42) -> pd.DataFrame:
    """Permutation importance (drop in ROC-AUC when a column is shuffled)."""
    from sklearn.inspection import permutation_importance

    cols = FEATURE_SETS[set_name]
    r = permutation_importance(model, data[cols], data["churned"], scoring="roc_auc",
                               n_repeats=5, random_state=random_state, n_jobs=1)
    return (pd.DataFrame({"feature": cols, "importance": r.importances_mean, "std": r.importances_std})
              .sort_values("importance", ascending=False).reset_index(drop=True))
