import numpy as np
import pytest

from src.model.battery import DEG_COST, ETA, add_battery_generators, battery_cost_curve, is_battery
from src.sweeps.battery_compare import agreement, energy_check, energy_path


def test_battery_modes_and_negative_v():
    class MD:
        data = {"elements": {"generator": {f"queue_{k}": {"p_min": 0.0, "p_max": 50.0} for k in "abcd"}}}
    md = MD()
    cands = [{"id": k, "fuel": "Battery", "capacity_mw": 50.0} for k in "abcd"]
    v = {"a": -5.0, "b": -5.0, "c": 20.0, "d": 20.0}
    add_battery_generators(md, cands, v, {"a": 1, "b": -1, "c": 0})
    g = md.data["elements"]["generator"]
    assert (g["queue_a"]["p_min"], g["queue_a"]["p_max"]) == (0.0, 50.0)
    assert np.isclose(g["queue_a"]["p_cost"]["values"]["1"], -5.0 / ETA + DEG_COST)
    assert (g["queue_b"]["p_min"], g["queue_b"]["p_max"]) == (-50.0, 0.0)
    assert np.isclose(g["queue_b"]["p_cost"]["values"]["1"], -5.0 * ETA)
    assert (g["queue_c"]["p_min"], g["queue_c"]["p_max"]) == (0.0, 0.0)
    assert (g["queue_d"]["p_min"], g["queue_d"]["p_max"]) == (-50.0, 50.0)
    pts = g["queue_d"]["p_cost"]["values"]
    assert np.isclose(pts[2][1] / 50.0, 20.0 / ETA + DEG_COST) and np.isclose(-pts[0][1] / 50.0, 20.0 * ETA)
    with pytest.raises(ValueError):
        battery_cost_curve(50.0, -100.0)
    battery_cost_curve(50.0, -27.0)
    assert is_battery(cands[0])


def test_energy_path_and_check_by_hand():
    caps = np.array([100.0])
    p = np.zeros((24, 1))
    p[0, 0] = ETA * 50.0
    e = energy_path(p, caps)
    assert np.isclose(e[0, 0], 100.0) and np.isclose(e[1, 0], 50.0)
    assert energy_check(p, caps)["end_below_start"] == 1
    p2 = np.zeros((24, 1))
    p2[0, 0] = -120.0
    chk = energy_check(p2, caps)
    assert chk["above_limit"] == 1 and chk["below_0"] == 0
    p3 = np.zeros((24, 1))
    p3[0, 0] = 200.0
    assert energy_check(p3, caps)["below_0"] == 1


def test_agreement():
    a = np.arange(10.0)
    r = agreement(a, 2 * a + 1)
    assert np.isclose(r["corr"], 1.0) and np.isclose(r["slope"], 2.0) and np.isclose(r["max_abs"], 10.0)


def hour_solution(load, v, caps=(100.0, 100.0), costs=(10.0, 60.0), cap_bat=30.0):
    """One-hour DC dispatch through EGRET: two thermal units and one battery at bus 1; returns (battery MW, bus-1 price)."""
    from egret.data.model_data import ModelData
    from egret.models.dcopf import solve_dcopf

    gen = lambda b, cap, c: {"bus": b, "in_service": True, "generator_type": "thermal", "p_min": 0.0, "p_max": cap, "pg": 0.0,
                             "p_cost": {"data_type": "cost_curve", "cost_curve_type": "polynomial",
                                        "values": {"0": 0.0, "1": c}}, "fuel": "G"}
    md = ModelData({"system": {"baseMVA": 100.0, "reference_bus": "1", "reference_bus_angle": 0.0},
                    "elements": {
                        "bus": {"1": {"base_kv": 100.0, "va": 0.0, "vm": 1.0}, "2": {"base_kv": 100.0, "va": 0.0, "vm": 1.0}},
                        "load": {"L": {"bus": "1", "in_service": True, "p_load": load}},
                        "branch": {"B": {"from_bus": "1", "to_bus": "2", "reactance": 0.1, "resistance": 0.0, "charging_susceptance": 0.0, "pf": 0.0, "in_service": True,
                                         "branch_type": "line", "rating_long_term": 1e4, "rating_short_term": 1e4,
                                         "rating_emergency": 1e4}},
                        "generator": {"g1": gen("1", caps[0], costs[0]), "g2": gen("2", caps[1], costs[1]),
                                      "queue_b": gen("1", cap_bat, 0.0)},
                        "storage": {}}})
    add_battery_generators(md, [{"id": "b", "fuel": "Battery", "capacity_mw": cap_bat}], {"b": v}, {})
    md = solve_dcopf(md, "gurobi", return_model=False, return_results=False)
    return md.data["elements"]["generator"]["queue_b"]["pg"], md.data["elements"]["bus"]["1"]["lmp"]


def test_unrestricted_battery_one_hour():
    p, price = hour_solution(load=100.0, v=40.0, caps=(60.0, 100.0))
    assert np.isclose(p, 30.0, atol=1e-4) and np.isclose(price, 60.0, atol=1e-4)
    p, price = hour_solution(load=100.0, v=40.0, caps=(90.0, 100.0))
    assert 0 < p < 30 and np.isclose(price, 40.0 / ETA + DEG_COST, atol=1e-4)
    p, price = hour_solution(load=50.0, v=40.0, caps=(100.0, 100.0))
    assert np.isclose(p, -30.0, atol=1e-4) and np.isclose(price, 10.0, atol=1e-4)


def two_bus_md(cost, load=50.0, cap_bat=30.0):
    """Two-bus ModelData with one negative-cost unit g1 and a battery generator queue_b at bus 1 (battery cost not yet set)."""
    gen = lambda cap, c, lo=0.0: {"bus": "1", "in_service": True, "generator_type": "thermal", "p_min": lo, "p_max": cap, "pg": 0.0,
                                  "p_cost": {"data_type": "cost_curve", "cost_curve_type": "polynomial",
                                             "values": {"0": 0.0, "1": c}}, "fuel": "G"}
    from egret.data.model_data import ModelData
    return ModelData({"system": {"baseMVA": 100.0, "reference_bus": "1", "reference_bus_angle": 0.0},
                      "elements": {
                          "bus": {"1": {"base_kv": 100.0, "va": 0.0, "vm": 1.0}},
                          "load": {"L": {"bus": "1", "in_service": True, "p_load": load}},
                          "branch": {}, "storage": {},
                          "generator": {"g1": gen(100.0, cost), "queue_b": gen(cap_bat, 0.0)}}})


def test_negative_v_single_resource_picks_one_direction():
    from egret.models.dcopf import solve_dcopf

    v, cap, cost = -20.0, 30.0, -20.0
    assert v / ETA < cost < v * ETA
    cand = [{"id": "b", "fuel": "Battery", "capacity_mw": cap}]

    def solve(mode):
        md = two_bus_md(cost)
        add_battery_generators(md, cand, {"b": v}, {} if mode is None else {"b": mode})
        g = solve_dcopf(md, "gurobi", return_model=False, return_results=False).data["elements"]["generator"]
        return g["queue_b"]["pg"], g["g1"]["pg"] * cost + g["queue_b"]["pg"] * (v / ETA + DEG_COST if g["queue_b"]["pg"] > 0 else v * ETA)

    p, obj = solve(None)
    fixed = {mode: solve(mode) for mode in (1, -1)}
    assert np.isclose(obj, min(o for _, o in fixed.values()), atol=1e-6)
    best = min(fixed, key=lambda k: fixed[k][1])
    assert np.isclose(p, fixed[best][0], atol=1e-4) and np.isclose(p, -cap, atol=1e-4)


def test_later_charge_stats():
    from src.sweeps.battery_compare import later_charge_stats
    price = np.array([[-10.0], [-10.0], [-20.0], [-10.0]])
    charge = np.array([[0.0], [0.0], [50.0], [0.0]])
    disch = np.array([[50.0], [50.0], [0.0], [50.0]])
    r = later_charge_stats(charge, disch, price)
    assert (r["later_lower"], r["later_equal"], r["no_later_charge"]) == (2, 0, 1)
    assert r["gap_quantiles"] == [10.0] * 5


def test_series25_battery_keys():
    import json
    from src.cases.texas.series25_batteries import battery_keys
    from src.sweeps.battery_day import storage_element
    gens = json.load(open("data/texas2k_series25.json"))["elements"]["generator"]
    closed = battery_keys(gens, include_open=False)
    assert len(closed) == 66 and abs(sum(gens[k]["p_max"] for k in closed) - 7304.9) < 1e-6
    keys = battery_keys(gens)
    assert len(keys) == 121 and set(closed) <= set(keys)
    e = storage_element("1", 50.0)
    assert e["energy_capacity"] == 100.0 and e["discharge_cost"] == DEG_COST
