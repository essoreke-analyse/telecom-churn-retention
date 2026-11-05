import numpy as np

from churn.evaluate import (
    evaluate_policy,
    expected_gain,
    policy_table,
    profit_by_status,
    profit_curve,
    sensitivity,
    success_rates_by_status,
)


def test_expected_gain_matches_worked_example():
    # clients A, B, C from the explanation: p, value
    gain = expected_gain([0.8, 0.4, 0.1], [200, 100, 50], success_rate=0.3, cost=10)
    assert np.allclose(gain, [38.0, 2.0, -8.5])


def test_profit_curve_simple_case():
    y = np.array([1, 0])
    value = np.array([100, 100])
    curve = profit_curve(y, value, order=np.array([0, 1]), success_rate=0.5, cost=10)
    assert np.allclose(curve, [0.0, 40.0, 30.0])


def test_evaluate_policy_counts():
    y = np.array([1, 1, 0, 0])
    value = np.array([100, 100, 100, 100])
    res = evaluate_policy(y, value, [True, False, True, False], 0.5, 10)
    assert res["contacted"] == 2
    assert res["churners_reached"] == 1
    assert res["recall"] == 0.5
    assert np.isclose(res["profit"], 40.0 - 10.0)


def test_hindsight_top_k_beats_contacting_everyone():
    rng = np.random.default_rng(0)
    n = 500
    proba = rng.random(n)
    y = (rng.random(n) < proba).astype(int)
    value = rng.uniform(0, 300, n)
    table = policy_table(y, value, proba, success_rate=0.3, cost=10)
    best = table.loc["top-k by probability (k chosen with hindsight)", "profit"]
    everyone = table.loc["contact everyone", "profit"]
    assert best >= everyone  # k = n is one of the candidates


def test_sensitivity_grid_shape_and_higher_success_not_worse():
    rng = np.random.default_rng(1)
    n = 400
    proba = rng.random(n)
    y = (rng.random(n) < proba).astype(int)
    value = rng.uniform(50, 300, n)
    profit, share = sensitivity(y, value, proba, [0.1, 0.3, 0.5], [5, 20])
    assert profit.shape == (2, 3)
    assert (share.values >= 0).all() and (share.values <= 1).all()
    assert profit.loc[5, 0.5] >= profit.loc[5, 0.1]

def test_success_rates_by_status_and_lower_rate_lowers_profit():
    y = np.array([1, 1, 0, 0])
    value = np.array([100, 100, 100, 100])
    inactive = np.array([True, False, True, False])
    rates = success_rates_by_status(inactive, active_rate=0.3, inactive_rate=0.1)
    assert np.allclose(rates, [0.1, 0.3, 0.1, 0.3])
    everyone = np.ones(4, bool)
    assert evaluate_policy(y, value, everyone, rates, 10)["profit"] < evaluate_policy(y, value, everyone, 0.3, 10)["profit"]


def test_profit_by_status_splits_the_total():
    y = np.array([1, 1, 0, 1])
    value = np.array([200, 100, 50, 80])
    inactive = np.array([True, False, True, False])
    contacted = np.array([True, True, True, False])
    split = profit_by_status(y, value, contacted, inactive, 0.3, 10)
    total = evaluate_policy(y, value, contacted, 0.3, 10)["profit"]
    assert np.isclose(split["profit_from_inactive"] + split["profit_from_active"], total)
    assert np.isclose(split["share_inactive_contacted"], 2 / 3)
