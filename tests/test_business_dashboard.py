import json

import numpy as np
import pandas as pd
import pytest

from retail_analytics.business import add_expected_value, best_campaign, gains_table, net_value_curve
from retail_analytics.dashboard import render_dashboard


def test_gains_perfect_model_captures_all_churners_first():
    actual = np.array([1] * 10 + [0] * 90)
    g = gains_table(actual, np.linspace(1, 0, 100))
    assert g["cum_churners_pct"].iloc[0] == 1.0
    assert g["cum_customers_pct"].iloc[-1] == pytest.approx(1.0)


def test_net_value_curve_and_best_campaign():
    scores = pd.DataFrame({"churn_probability": [0.9, 0.5, 0.1], "predicted_clv_12mo": [100.0, 10.0, 10.0]})
    ranked = add_expected_value(scores)
    curve = net_value_curve(ranked, cost=5, success_rate=0.5)
    assert curve["net_value"].tolist() == pytest.approx([0, 40, 37.5, 33.0])
    assert best_campaign(ranked, 5, 0.5)["contacted"] == 1


def test_render_dashboard_fills_and_escapes():
    tpl = "<script>/*__CHARTJS__*/</script><script>const R=/*__RISK_DATA__*/;const T=/*__TEST_DATA__*/;" \
          "const M=/*__META__*/;</script>"
    risk = pd.DataFrame([{"customer_id": 1, "segment": "</script><b>", "recency_days": 1, "frequency": 1,
                          "monetary": 1.0, "churn_probability": 0.5, "predicted_clv_12mo": 2.0,
                          "clv_was_capped": False, "expected_value_at_risk": 1.0}])
    test = pd.DataFrame([{"customer_id": 1, "actual_churned": 1, "churn_probability": 0.5}])
    html = render_dashboard(tpl, "var x='</script>';", risk, test, {"a": 1})
    assert "/*__" not in html
    assert html.count("</script>") == 2
    r = json.loads(html.split("const R=")[1].split(";const T=")[0].replace("<\\/", "</"))
    assert r[0]["customer_id"] == "1"


def test_one_time_buyers_get_their_own_spend_not_a_negative_population_mean():
    from retail_analytics.clv import expected_avg_spend

    class FakeGG:  # Gamma-Gamma with q < 1: population mean p*v/(q-1) is negative
        def conditional_expected_average_profit(self, frequency, monetary_value):
            return pd.Series(np.where(frequency > 0, monetary_value * 1.1, -50.0), index=frequency.index)

    freq = pd.Series([0, 3])
    out = expected_avg_spend(FakeGG(), freq, pd.Series([0.0, 100.0]), pd.Series([40.0, 90.0]))
    assert out.tolist() == pytest.approx([40.0, 110.0])
