"""Quantile mapping of series25 thermal costs to ERCOT offers keeps cost order; costs rise with output."""
import numpy as np
import pytest

from src.cases.texas.series25_thermal_costs import (STATS, apply_ercot_thermal_costs, piecewise_points,
                                                    quantile_of_rank, thermal_cost_table)


def make_gens(n=12):
    rng = np.random.default_rng(0)
    c1 = rng.uniform(3, 8, n)
    return {str(i): {"fuel": "ng", "p_max": 150.0, "p_min": 50.0,
                     "p_cost": {"data_type": "cost_curve", "cost_curve_type": "polynomial",
                                "values": {"0": 0.0, "1": c1[i], "2": 0.001, "3": 0.0}}} for i in range(n)}


def test_quantile_of_rank():
    q = quantile_of_rank(np.array([5.0, 1.0, 3.0]))
    assert np.allclose(q, [5 / 6, 1 / 6, 0.5])


def test_piecewise_points_hand_case():
    x, c = piecewise_points(np.array([40.0]), np.array([100.0]), np.array([[10.0, 20.0, 30.0, 40.0]]), np.array([2.0]))
    assert np.allclose(x, [[40, 40, 50, 75, 100]])
    assert np.allclose(c, [[80, 80, 80 + 20 * 10, 80 + 200 + 25 * 30, 80 + 200 + 750 + 25 * 40]])


@pytest.mark.skipif(not STATS.exists(), reason="run src.ercot.thermal_offer_costs first")
def test_order_kept_and_costs_monotone():
    gens = make_gens()
    t = thermal_cost_table(gens, 8)
    t = t.sort_values("mc75_before")
    assert (np.diff(t["p75"].to_numpy()) >= 0).all()
    assert (t[["p25", "p50", "p75", "p100"]].diff(axis=1).dropna(axis=1).to_numpy() >= 0).all()
    apply_ercot_thermal_costs(gens, 8)
    for g in gens.values():
        pts = np.array(g["p_cost"]["values"])
        assert pts[0, 0] == g["p_min"] and pts[-1, 0] == g["p_max"]
        assert (np.diff(pts[:, 0]) > 0).all() and (np.diff(pts[:, 1]) >= 0).all()
        assert g["startup_cost"][0][1] > 0
