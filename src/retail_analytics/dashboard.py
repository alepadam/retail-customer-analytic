"""Build the standalone HTML dashboard from the pipeline outputs.

The data and Chart.js are embedded in the file, so it opens offline in any
browser with no setup. Rebuild with `python -m retail_analytics.dashboard`
after re-running the pipeline (or let the pipeline do it).
"""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from .config import load_config

RISK_FIELDS = ["customer_id", "segment", "recency_days", "frequency", "monetary", "churn_probability",
               "predicted_clv_12mo", "clv_was_capped", "expected_value_at_risk"]
TEST_FIELDS = ["customer_id", "actual_churned", "churn_probability"]
PLACEHOLDERS = ["/*__CHARTJS__*/", "/*__RISK_DATA__*/", "/*__TEST_DATA__*/", "/*__META__*/"]


def _records(df: pd.DataFrame, fields: list[str]) -> str:
    out = df[fields].copy()
    out["customer_id"] = out["customer_id"].astype(str)
    # "</" inside a <script> block would end it early; escape it.
    return json.dumps(out.to_dict(orient="records"), separators=(",", ":")).replace("</", "<\\/")


def render_dashboard(template: str, chartjs: str, risk: pd.DataFrame, test: pd.DataFrame, meta: dict) -> str:
    for p in PLACEHOLDERS:
        if template.count(p) != 1:
            raise ValueError(f"Template must contain {p} exactly once.")
    return (template
            .replace("/*__CHARTJS__*/", chartjs.replace("</script", "<\\/script"))
            .replace("/*__RISK_DATA__*/", _records(risk, RISK_FIELDS))
            .replace("/*__TEST_DATA__*/", _records(test, TEST_FIELDS))
            .replace("/*__META__*/", json.dumps(meta)))


def build_dashboard(risk: pd.DataFrame | None = None, test: pd.DataFrame | None = None,
                    metrics: dict | None = None) -> None:
    cfg = load_config()
    processed = cfg.path("processed_dir")
    risk = risk if risk is not None else pd.read_csv(processed / "customer_risk_scores.csv",
                                                     dtype={"customer_id": str})
    test = test if test is not None else pd.read_csv(processed / "test_set_scores.csv",
                                                     dtype={"customer_id": str})
    if metrics is None:
        metrics = json.loads((cfg.path("reports_dir") / "metrics.json").read_text(encoding="utf-8"))
    meta = {
        "scoring_date": metrics["data"]["scoring_date"],
        "test_snapshot": metrics["churn"]["test_snapshot"],
        "test_roc_auc": metrics["churn"]["test"]["roc_auc"],
        "churn_window_days": cfg.churn["window_days"],
        "active_lookback_days": cfg.churn["active_lookback_days"],
        "model": metrics["churn"]["best_model"],
        "features": metrics["churn"]["best_features"],
        "capped_customers": int(risk["clv_was_capped"].astype(bool).sum()),
        "cap_multiple": cfg.clv["cap_multiple_of_history"],
        "generated": dt.date.today().isoformat(),
    }
    html = render_dashboard(cfg.path("dashboard_template").read_text(encoding="utf-8"),
                            cfg.path("chartjs").read_text(encoding="utf-8"), risk, test, meta)
    cfg.path("dashboard").write_text(html, encoding="utf-8")
    print(f"Dashboard written: {cfg.raw['paths']['dashboard']} ({len(risk):,} customers, {len(html) / 1e6:.1f} MB)")


if __name__ == "__main__":
    build_dashboard()
