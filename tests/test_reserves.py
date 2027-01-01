"""Reserve constraints on the 3-bus 24-hour UC: requirement is met and bounded by headroom and ramp."""
import json

import numpy as np
import pyomo.environ as pyo
from egret.data.model_data import ModelData
from egret.models.unit_commitment import create_tight_unit_commitment_model

from src.sweeps.battery_day import storage_element
from src.model.reserves import add_reserves, quick_start_units, reserve_table

REQ = 20.0


def test_quick_start_units():
    gens = {"a": {"src_fuel": "ng", "p_max": 50.0}, "b": {"src_fuel": "ng", "p_max": 300.0}, "c": {"src_fuel": "coal", "p_max": 50.0}}
    assert quick_start_units(gens) == ["a"]


def test_reserve_constraints_hold():
    md = ModelData.read("data/three_bus_uc.json")
    m = create_tight_unit_commitment_model(md)
    add_reserves(m, md, np.full(24, REQ), np.full(24, REQ), [])
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    res = pyo.SolverFactory("gurobi").solve(m)
    assert str(res.solver.termination_condition) == "optimal"
    tab = reserve_table(m, md)
    assert (tab.thermal_mw >= REQ - 1e-4).all()
    for (g, t), r in m.ReserveThermal.items():
        head = pyo.value(m.MaximumPowerOutput[g, t] * m.UnitOn[g, t] - m.PowerGenerated[g, t])
        ramp = pyo.value(m.NominalRampUpLimit[g] / 6.0 * m.UnitOn[g, t])
        assert pyo.value(r) <= min(head, ramp) + 1e-6


def _model(online_mw, total_mw, base=100.0):
    """3-bus day at baseMVA `base` plus a 40 MW quick-start gas unit and a 30 MW storage unit; returns (model, md, table) after solving."""
    with open("data/three_bus_uc.json") as f:
        d = json.load(f)
    d["system"]["baseMVA"] = base
    d["elements"]["generator"]["Q"] = {**d["elements"]["generator"]["G1"], "p_min": 0.0, "p_max": 40.0, "ramp_up_60min": 40.0, "ramp_down_60min": 40.0,
                                        "initial_status": -10, "initial_p_output": 0.0, "src_fuel": "ng",
                                        "p_cost": {"data_type": "cost_curve", "cost_curve_type": "piecewise", "values": [[0.0, 0.0], [40.0, 4000.0]]}}
    d["elements"]["storage"] = {"B": storage_element("Bus2", 30.0)}
    md = ModelData(d)
    md.data["system"]["reserve_requirement"] = {"data_type": "time_series", "values": [0.0] * 24}
    m = create_tight_unit_commitment_model(md)
    add_reserves(m, md, np.full(24, online_mw), np.full(24, total_mw), quick_start_units(md.data["elements"]["generator"]))
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    res = pyo.SolverFactory("gurobi").solve(m)
    assert str(res.solver.termination_condition) == "optimal"
    return m, md, reserve_table(m, md)


def test_units_and_headroom_at_base_100():
    m, md, tab = _model(20.0, 40.0)
    assert (tab.slack_online_mw < 1e-6).all() and (tab.slack_total_mw < 1e-6).all()
    assert (tab.thermal_mw + tab.storage_mw >= 20.0 - 1e-4).all()
    assert (tab.thermal_mw + tab.storage_mw + tab.quick_offline_mw >= 40.0 - 1e-4).all()
    assert (tab.quick_offline_mw <= 40.0 + 1e-6).all()
    for (g, t), r in m.ReserveThermal.items():
        assert pyo.value(r) <= pyo.value(m.MaximumPowerAvailable[g, t] - m.PowerGenerated[g, t]) + 1e-8
    for (s, t), r in m.ReserveStorage.items():
        assert pyo.value(r) * 100.0 <= 30.0 + 1e-6
    print("easy: thermal", tab.thermal_mw.iloc[0], "storage", tab.storage_mw.iloc[0], "quick_offline", tab.quick_offline_mw.iloc[0])


def test_slack_equals_shortfall_when_requirement_exceeds_capacity():
    req = 5000.0
    m, md, tab = _model(req, req + 100.0)
    short_on = req - (tab.thermal_mw + tab.storage_mw)
    short_tot = req + 100.0 - (tab.thermal_mw + tab.storage_mw + tab.quick_offline_mw)
    assert (tab.slack_online_mw > 1.0).all()
    assert (tab.slack_online_mw >= short_on - 1e-4).all()
    assert np.allclose(tab.slack_online_mw + tab.slack_total_mw, np.maximum(short_on, short_tot), atol=1e-4)
    assert np.allclose(tab.slack_total_mw, np.maximum(short_tot - tab.slack_online_mw, 0.0), atol=1e-4)
    for v in m.component_data_objects(pyo.Var):
        if v.is_integer() and v.value is not None:
            v.fix(round(v.value))
    pyo.TransformationFactory("core.relax_integer_vars").apply_to(m)
    pyo.SolverFactory("gurobi").solve(m)
    tab = reserve_table(m, md)
    dsum = tab.dual_online + tab.dual_total
    assert (dsum <= 5000.0 + 1e-3).all() and dsum.max() > 4999.0
    print("infeasible requirement: slack_online", tab.slack_online_mw.iloc[0], "slack_total", tab.slack_total_mw.iloc[0], "dual_sum", dsum.iloc[0])
