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
    tpl = "<style>/*__FONTS__*/</style><script>const DATA = /*__DATA__*/;</script>"
    data = {"meta": {"note": "</script><b>"}, "risk": [["1", "At risk", 0.5, 2.0, 10]], "test": [[1, 0.5]]}
    html = render_dashboard(tpl, "@font-face{}", data)
    assert "/*__" not in html
    assert html.count("</script>") == 1
    payload = html.split("const DATA = ")[1].rsplit(";</script>", 1)[0].replace("<\\/", "</")
    assert json.loads(payload)["risk"][0][0] == "1"


def test_net_value_counts_margin_not_revenue():
    ranked = add_expected_value(pd.DataFrame({"churn_probability": [0.5], "predicted_clv_12mo": [100.0]}))
    assert net_value_curve(ranked, cost=5, success_rate=0.5, margin=0.4)["net_value"].tolist() == pytest.approx([0, 5])


def test_moves_split_value_at_risk_by_cumulative_share():
    from retail_analytics.business import assign_moves

    scores = pd.DataFrame({"churn_probability": [1.0] * 4, "predicted_clv_12mo": [50.0, 30.0, 15.0, 5.0]})
    moves = assign_moves(add_expected_value(scores), 0.5, 0.8)
    assert moves.tolist() == ["Call now", "Nudge", "Leave alone", "Leave alone"]


def test_every_score_pair_gets_one_named_segment():
    from retail_analytics.features import NAMED_SEGMENTS, named_segment

    names = {named_segment(r, f) for r in range(1, 6) for f in range(1, 6)}
    assert names == set(NAMED_SEGMENTS)


def test_one_time_buyers_get_their_own_spend_not_a_negative_population_mean():
    from retail_analytics.clv import expected_avg_spend

    class FakeGG:  # Gamma-Gamma with q < 1: population mean p*v/(q-1) is negative
        def conditional_expected_average_profit(self, frequency, monetary_value):
            return pd.Series(np.where(frequency > 0, monetary_value * 1.1, -50.0), index=frequency.index)

    freq = pd.Series([0, 3])
    out = expected_avg_spend(FakeGG(), freq, pd.Series([0.0, 100.0]), pd.Series([40.0, 90.0]))
    assert out.tolist() == pytest.approx([40.0, 110.0])
