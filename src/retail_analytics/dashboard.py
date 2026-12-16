"""Build "Linger", the standalone retention dashboard, from the pipeline outputs.

Everything the page needs — data, fonts, code — is embedded in one HTML file,
so it opens offline in any browser and deploys to GitHub Pages as-is.
Rebuild with `python -m retail_analytics.dashboard` (the pipeline does it too).
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import subprocess

import pandas as pd

from .config import PROJECT_ROOT, load_config

PLACEHOLDERS = ["/*__FONTS__*/", "/*__DATA__*/"]
FONTS = [  # (family, weight, file)
    ("Inter", 400, "inter-latin-400-normal.woff2"),
    ("Inter", 500, "inter-latin-500-normal.woff2"),
    ("Inter", 600, "inter-latin-600-normal.woff2"),
    ("Space Grotesk", 500, "space-grotesk-latin-500-normal.woff2"),
    ("Space Grotesk", 700, "space-grotesk-latin-700-normal.woff2"),
]


def font_css(fonts_dir) -> str:
    """@font-face rules with the font files embedded as base64."""
    rules = []
    for family, weight, name in FONTS:
        b64 = base64.b64encode((fonts_dir / name).read_bytes()).decode("ascii")
        rules.append(f'@font-face{{font-family:"{family}";font-style:normal;font-weight:{weight};'
                     f'font-display:swap;src:url(data:font/woff2;base64,{b64}) format("woff2")}}')
    return "\n".join(rules)


def repo_url() -> str | None:
    """https URL of the git remote 'origin', if there is one."""
    try:
        url = subprocess.run(["git", "remote", "get-url", "origin"], cwd=PROJECT_ROOT, capture_output=True,
                             text=True, check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if url.startswith("git@github.com:"):
        url = "https://github.com/" + url.split(":", 1)[1]
    return url.removesuffix(".git") if url.startswith("https://") else None


def dashboard_data(risk: pd.DataFrame, test: pd.DataFrame, metrics: dict, cfg) -> dict:
    """Compact JSON payload: rows as arrays to keep the file small."""
    seg = risk["segment_detail"] if "segment_detail" in risk else risk["segment"]
    risk_rows = [[str(c), s, round(float(p), 4), round(float(v), 2), int(d)]
                 for c, s, p, v, d in zip(risk["customer_id"], seg, risk["churn_probability"],
                                          risk["predicted_clv_12mo"], risk["recency_days"], strict=True)]
    test_rows = [[int(y), round(float(p), 4)] for y, p in zip(test["actual_churned"], test["churn_probability"],
                                                              strict=True)]
    b = cfg.business
    meta = {
        "scoring_date": metrics["data"]["scoring_date"],
        "data_start": metrics["data"]["first_date"],
        "data_end": metrics["data"]["last_date"],
        "test_snapshot": metrics["churn"]["test_snapshot"],
        "test_roc_auc": metrics["churn"]["test"]["roc_auc"],
        "window_days": cfg.churn["window_days"],
        "active_lookback_days": cfg.churn["active_lookback_days"],
        "model": metrics["churn"]["best_model"],
        "features": metrics["churn"]["best_features"],
        "cost": b["retention_cost_per_customer"],
        "success": b["retention_success_rate"],
        "margin": b["gross_margin"],
        "call_now_share": b["call_now_value_share"],
        "nudge_share": b["nudge_value_share"],
        "generated": dt.date.today().isoformat(),
        "repo_url": repo_url(),
    }
    return {"meta": meta, "risk": risk_rows, "test": test_rows}


def render_dashboard(template: str, fonts: str, data: dict) -> str:
    for p in PLACEHOLDERS:
        if template.count(p) != 1:
            raise ValueError(f"Template must contain {p} exactly once.")
    # "</" inside a <script> block would end it early.
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    return template.replace("/*__FONTS__*/", fonts).replace("/*__DATA__*/", payload)


def build_dashboard(risk: pd.DataFrame | None = None, test: pd.DataFrame | None = None,
                    metrics: dict | None = None) -> str:
    cfg = load_config()
    processed = cfg.path("processed_dir")
    if risk is None:
        risk = pd.read_csv(processed / "customer_risk_scores.csv", dtype={"customer_id": str})
    if test is None:
        test = pd.read_csv(processed / "test_set_scores.csv", dtype={"customer_id": str})
    if metrics is None:
        metrics = json.loads((cfg.path("reports_dir") / "metrics.json").read_text(encoding="utf-8"))
    html = render_dashboard(cfg.path("dashboard_template").read_text(encoding="utf-8"),
                            font_css(cfg.path("fonts_dir")), dashboard_data(risk, test, metrics, cfg))
    out = cfg.path("dashboard")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"Dashboard written: {cfg.raw['paths']['dashboard']} ({len(risk):,} customers, {len(html) / 1e6:.1f} MB)")
    return html


if __name__ == "__main__":
    build_dashboard()
