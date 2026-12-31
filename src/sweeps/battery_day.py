"""Full-day (24 h) dispatch of the hourly SCDCOPF model stacked over 24 hours, with batteries as EGRET storage.

Same generators, p_min/p_max, costs, ORDC relief, soft limits and contingency rows as the hourly model, plus the
battery energy coupling; no commitment, ramping or minimum up/down effects.  A battery is a charge and a
discharge variable (continuous, no binaries) with DEG_COST $/MWh on the discharge, so the day is one LP.
v_t ($/MWh) of a battery is the dual of its energy balance.
"""

import gc
import json
import time
from pathlib import Path

import numpy as np
import pyomo.environ as pyo
import egret.common.lazy_ptdf_utils as lpu
from egret.models.unit_commitment import create_tight_unit_commitment_model, _solve_unit_commitment
from egret.model_library.unit_commitment.uc_utils import SlackType

from src.model.battery import DEG_COST, DURATION_H, ETA, SOC_START, is_battery
from src.model.relief import ALL_LOAD_BUSES
from src.model.scdcopf import MAX_VIOLATIONS_PER_ITERATION
from src.sweeps.uc_timing_check import uc_model_data
from src.sweeps.uc_vs_dispatch import add_queue_to_uc, add_relief_to_uc, enforce_uc_rows, uc_duals


def storage_element(bus, P):
    """EGRET storage element: power P MW both ways, DURATION_H h, start/end SOC 50%, discharge cost DEG_COST."""
    return {"bus": bus, "in_service": True, "max_discharge_rate": P, "max_charge_rate": P,
            "min_discharge_rate": 0.0, "min_charge_rate": 0.0,
            "ramp_up_output_60min": P, "ramp_down_output_60min": P,
            "ramp_up_input_60min": P, "ramp_down_input_60min": P,
            "energy_capacity": DURATION_H * P, "minimum_state_of_charge": 0.0,
            "charge_efficiency": ETA, "discharge_efficienty": ETA, "retention_rate_60min": 1.0,
            "initial_state_of_charge": SOC_START, "end_state_of_charge": SOC_START,
            "charge_cost": 0.0, "discharge_cost": DEG_COST}


def add_batteries_to_uc(md, case, bits):
    """Built Battery candidates as EGRET storage elements (list of candidate ids), 2 h, start/end SOC 50%, discharge cost DEG_COST."""
    stor = md.data["elements"].setdefault("storage", {})
    ids = []
    for on, c in zip(bits, case.candidates()):
        if on and is_battery(c):
            stor[f"bat_{c['id']}"] = storage_element(c["bus"], c["capacity_mw"])
            ids.append(c["id"])
    return ids


def make_dispatch_like(md):
    """Turn every generator into a fixed-on unit with p_min..p_max and no ramp or up/down limits."""
    for g in md.data["elements"]["generator"].values():
        pmax = np.max(g["p_max"]["values"] if isinstance(g["p_max"], dict) else g["p_max"])
        g.update(fixed_commitment=1, ramp_up_60min=pmax, ramp_down_60min=pmax, startup_capacity=pmax,
                 shutdown_capacity=pmax, min_up_time=1, min_down_time=1, initial_status=24,
                 initial_p_output=0.0, startup_cost=[[1, 0.0]], shutdown_cost=0.0)


def take_polynomial_costs(md):
    """Move each quadratic generator cost out of md (EGRET UC would linearize it); {name: (c1, c2)} in $/MWh, $/MW^2h.

    The hourly SCDCOPF solves the exact quadratic, so solve_day_lp puts it back into the objective."""
    quad = {}
    for name, g in md.data["elements"]["generator"].items():
        c = g["p_cost"]
        if c.get("cost_curve_type") == "polynomial" and c["values"].get("2", 0.0) != 0.0:
            quad[name] = (c["values"].get("1", 0.0), c["values"]["2"])
            g["p_cost"] = {"data_type": "cost_curve", "cost_curve_type": "polynomial",
                           "values": {"0": 0.0, "1": 0.0, "2": 0.0}}
    return quad


def add_quadratic_costs(m, quad, base_mva):
    """Add sum_t c1*P + c2*P^2 (P in MW = PowerGenerated * base_mva) of the generators in quad to the objective."""
    cost = sum(c1 * base_mva * m.PowerGenerated[g, t] + c2 * (base_mva * m.PowerGenerated[g, t]) ** 2
               for g, (c1, c2) in quad.items() if g in m.ThermalGenerators for t in m.TimePeriods)
    m.TotalCostObjective.expr = m.TotalCostObjective.expr + cost


def day_model_data(case, snaps, bits, ctg_names):
    """(md, battery candidate ids, quad) of the full-day model for one build; quad: see take_polynomial_costs."""
    assert case.relief_buses() == ALL_LOAD_BUSES, "full day puts relief at every load bus; hourly model must too"
    md = uc_model_data(case, snaps, ctg_names)
    nb_bits = [b and not is_battery(c) for b, c in zip(bits, case.candidates())]
    add_queue_to_uc(md, case, snaps, nb_bits)
    add_relief_to_uc(md, case)
    ids = add_batteries_to_uc(md, case, bits)
    make_dispatch_like(md)
    quad = take_polynomial_costs(md)
    return md, ids, quad


def battery_values(m, ids, base_mva):
    """(v (T, nb) $/MWh, p (T, nb) MW net discharge, soc (T, nb), mode (T, nb) in {+1 discharge, -1 charge, 0 idle}) from a solved day.

    v = -dual of the energy balance / energy capacity in MWh (dual is per unit of SOC fraction; capacity in pu x base_mva); v/ETA is the discharge price."""
    T = list(m.TimePeriods)
    v = np.zeros((len(T), len(ids)))
    p, soc, mode = np.zeros_like(v), np.zeros_like(v), np.zeros_like(v, dtype=int)
    for j, i in enumerate(ids):
        s = f"bat_{i}"
        for h, t in enumerate(T):
            y = m.dual.get(m.EnergyConservation[s, t], 0.0) or 0.0
            v[h, j] = -y / (pyo.value(m.MaximumEnergyStorage[s]) * base_mva)
            out, inp = pyo.value(m.PowerOutputStorage[s, t]), pyo.value(m.PowerInputStorage[s, t])
            p[h, j] = (out - inp) * base_mva
            mode[h, j] = int(np.sign(p[h, j])) if abs(p[h, j]) > 1e-3 else 0
            soc[h, j] = pyo.value(m.SocStorage[s, t])
    return v, p, soc, mode


def relax_storage_modes(m):
    """Both storage mode variables fixed at 1 and the complementarity row off: charge and discharge are free in [0, P]."""
    for var in (m.InputStorage, m.OutputStorage):
        for x in var.values():
            x.domain = pyo.UnitInterval
            x.fix(1.0)
    m.InputOutputComplementarity.deactivate()


def solve_day_lp(md, ids, quad, timelimit=3600.0):
    """Day LP (batteries continuous, no binaries) with enforced contingency/line rows; duals from the final solve.

    Returns the dict of uc_duals (rows, lam, lmp, buses) plus v, p, soc, mode (see battery_values; mode is
    the sign of p), m-free scalars obj, charge_mw, discharge_mw (T, nb), enforce_rounds, enforce_rows, lp_s."""
    t0 = time.perf_counter()
    m = create_tight_unit_commitment_model(md, slack_type=SlackType.TRANSMISSION_LIMITS, relaxed=True)
    m._ptdf_options["max_violations_per_iteration"] = MAX_VIOLATIONS_PER_ITERATION
    lpu.uc_instance_binary_relaxer(m, None)
    relax_storage_modes(m)
    base = md.data["system"]["baseMVA"]
    add_quadratic_costs(m, quad, base)
    solver = pyo.SolverFactory("gurobi_persistent")
    m, _, solver = _solve_unit_commitment(m, solver, 0.001, timelimit, False, False, {"Threads": 1}, None, False)
    vars_to_load = [x for t in m.TimePeriods for x in m.TransmissionBlock[t].p_nw.values()]
    lpu.uc_instance_binary_relaxer(m, solver)
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    solver.solve(m, tee=False, load_solutions=False)
    solver.load_vars(vars_to_load)
    r, n = enforce_uc_rows(m, md, solver, vars_to_load)
    solver.load_vars()
    solver.load_duals()
    out = dict(zip(("rows", "lam", "lmp", "buses"), uc_duals(m, list(m.TimePeriods), base)))
    v, p, soc, mode = battery_values(m, ids, base)
    gm = solver._solver_model
    res = {**out, "v": v, "p": p, "soc": soc, "mode": mode, "obj": gm.ObjVal, "lp_status": int(gm.Status),
           "charge_mw": charge_discharge(m, ids, base, m.PowerInputStorage),
           "discharge_mw": charge_discharge(m, ids, base, m.PowerOutputStorage),
           "enforce_rounds": r, "enforce_rows": n, "lp_s": time.perf_counter() - t0}
    del solver, gm, m
    gc.collect()
    return res


def charge_discharge(m, ids, base_mva, var):
    """(T, nb) MW of a storage power variable."""
    return np.array([[pyo.value(var[f"bat_{i}", t]) * base_mva for i in ids] for t in m.TimePeriods]).reshape(len(m.TimePeriods), len(ids))
