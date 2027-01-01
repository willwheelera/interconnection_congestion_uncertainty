"""Timing check: one 24-hour unit commitment (EGRET) vs 24 single-hour SCDCOPF solves.

Same network, same hourly zone load scales, no queue project built, Gurobi Threads=1.
Variants of the UC: (a) base-case transmission limits only, (b) plus the post-contingency
limits of the contingencies that the hourly SCDCOPF solves put in their models.
ACTIVSg2000 has no fuel types, ramp, min up/down or startup data, so UC defaults are
assigned by marginal cost class (see UC_CLASSES).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo
from egret.data.model_data import ModelData
from egret.models.unit_commitment import (create_tight_unit_commitment_model,
                                          _solve_unit_commitment, _save_uc_results)

from src.cases.registry import get_case
from src.model.fleet import apply_fleet_recipe
from src.model.relief import (GENFUEL_GROUP, RENEWABLE_OFFER, load_wind_regions, make_renewables_curtailable,
                             tag_base_renewables, wind_unit_cf)
from src.model.scdcopf import build_persistent

# class: (min_up h, min_down h, ramp fraction of p_max per hour, startup $/MW of p_max)
UC_CLASSES = {"base": (8, 8, 0.5, 100.0), "mid": (4, 4, 1.0, 40.0), "peak": (1, 1, 1.0, 10.0)}
BASE_C1, MID_C1 = 12.0, 20.0   # marginal cost ($/MWh) boundaries between classes


def day_snapshots(day: str, nhours: int) -> list[dict]:
    """The first `nhours` snapshots of calendar day `day` (YYYY-MM-DD)."""
    f = Path(__file__).resolve().parents[2] / "data" / "hour_snapshots" / f"{day[:4]}_{day[5:7]}.json"
    snaps = [s for s in json.loads(f.read_text())["snapshots"] if s["timestamp"].startswith(day)]
    return snaps[:nhours]


def hourly_baseline(case, snaps) -> dict:
    """Build and solve the single-hour SCDCOPF for each snapshot, no queue project built.

    Returns per-hour setup and solve seconds (arrays, shape (H,)), signed mu dicts per hour,
    and the union of contingencies present in the solved models.
    """
    out = {"setup_s": [], "solve_s": [], "mu": [], "ctgs": set(), "lam": []}
    for s in snaps:
        t0 = time.perf_counter()
        pm = build_persistent(case, s, threads=1, relief_buses=case.relief_buses())
        t1 = time.perf_counter()
        pm.solve([0] * len(pm.names))
        t2 = time.perf_counter()
        out["setup_s"].append(t1 - t0)
        out["solve_s"].append(t2 - t1)
        out["mu"].append(pm.signed_mu)
        out["lam"].append(pm.lam)
        out["ctgs"] |= {k.split(":")[1] for k in pm.signed_mu if k.startswith("ctg:")}
        out["ctgs"] |= {c for c in _model_contingencies(pm.m)}
    return out


def _model_contingencies(m) -> set:
    """Contingency names that have a post-contingency flow constraint in model `m`."""
    names = set()
    for blk in m.component_data_objects(pyo.Block, descend_into=True):
        c = getattr(blk, "ineq_pf_contingency_branch_thermal_bounds", None)
        if c is not None:
            names |= {cn for (cn, _) in c.keys()}
    c = getattr(m, "ineq_pf_contingency_branch_thermal_bounds", None)
    if c is not None:
        names |= {cn for (cn, _) in c.keys()}
    return names


def classify(c1: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """UC class index (0 base, 1 mid, 2 peak) from marginal cost c1 (G,); fixed (G,) bool -> base."""
    cls = np.where(c1 < BASE_C1, 0, np.where(c1 < MID_C1, 1, 2))
    return np.where(fixed, 0, cls)


def uc_model_data(case, snaps, ctg_names) -> ModelData:
    """UC ModelData: case network, hourly zone-scaled loads, defaulted thermal unit data."""
    d = json.loads(Path(case.case_file).read_text())
    el, sysd = d["elements"], d["system"]
    apply_fleet_recipe(el["generator"], case.recipe, pd.Timestamp(snaps[0]["timestamp"]).month)
    for b in el["branch"].values():
        b["rating_emergency"] = case.recipe.emergency_factor * b["rating_long_term"]
    zone = {k: v["zone"] for k, v in el["bus"].items()}
    scales = np.array([[s["zone_scales"][zone[l["bus"]]] for l in el["load"].values()]
                       for s in snaps])
    for j, l in enumerate(el["load"].values()):
        l["p_load"] = {"data_type": "time_series", "values": list(l["p_load"] * scales[:, j])}
    gens = el["generator"]
    c1 = np.array([g["p_cost"]["values"]["1"] if g["p_cost"]["cost_curve_type"] == "polynomial" else 0.0
                   for g in gens.values()])
    pmin = np.array([g["p_min"] for g in gens.values()])
    pmax = np.array([g["p_max"] for g in gens.values()])
    cls = classify(c1, pmin == pmax)
    for g, k, pn, px in zip(gens.values(), cls, pmin, pmax):
        up, dn, rf, su = UC_CLASSES[("base", "mid", "peak")[k]]
        on = k < 2
        pn_start = pn
        if g.get("ercot_costs"):
            on = g["initial_on"]
            up, dn, rf, su = g["min_up_time"], g["min_down_time"], 1.0, g["startup_cost"][0][1] / px
            pn_start = px
        g["src_fuel"] = g.get("fuel")
        g.update(fuel="C", ramp_up_60min=max(rf * px, pn), ramp_down_60min=max(rf * px, pn),
                 startup_capacity=pn_start, shutdown_capacity=pn_start, min_up_time=up, min_down_time=dn,
                 initial_status=24 if on else -24, initial_p_output=pn if on else 0.0,
                 startup_cost=[[dn, su * px]], shutdown_cost=0.0)
        if pn == px:
            g["fixed_commitment"] = 1
    cap = case.recipe.shadow_price_cap
    sysd.update(time_keys=[str(i + 1) for i in range(len(snaps))], time_period_length_minutes=60,
                transmission_flow_violation_cost=cap, contingency_flow_violation_cost=cap)
    all_c = el["contingency"]
    el["contingency"] = {k: all_c[k] for k in ctg_names}
    md = ModelData(d)
    if case.recipe.curtailable_renewables:
        tag_base_renewables(md)
        derate_base_renewables_hourly(md, snaps, case.recipe.renewable_offer, load_wind_regions(case))
    return md


def derate_base_renewables_hourly(md, snaps, offer: float = RENEWABLE_OFFER, region_map: dict | None = None) -> None:
    """Make tagged base wind/solar curtailable with hourly p_max = capacity x snapshot capacity factor (wind: its region's, with region_map)."""
    make_renewables_curtailable(md, offer)
    unit_cfs = [wind_unit_cf(s, region_map) for s in snaps]
    for k, g in md.data["elements"]["generator"].items():
        if g.get("fuel_group") in GENFUEL_GROUP.values():
            cf = np.array([u.get(k, (s.get("renewable_cf") or {}).get(g["fuel_group"], 1.0)) for s, u in zip(snaps, unit_cfs)])
            cap = g["p_max"]
            g["p_max"] = {"data_type": "time_series", "values": (cap * cf).tolist()}
            g.update(ramp_up_60min=cap, ramp_down_60min=cap, startup_capacity=0.0,
                     shutdown_capacity=0.0, min_up_time=1, min_down_time=1, initial_status=24,
                     initial_p_output=0.0, startup_cost=[[1, 0.0]], shutdown_cost=0.0,
                     fixed_commitment=1)


def solve_uc(md, timelimit: float, mipgap: float = 0.001) -> dict:
    """Build and solve the tight UC with lazy PTDF constraints; times, gap, binary count."""
    t0 = time.perf_counter()
    m = create_tight_unit_commitment_model(md)
    t1 = time.perf_counter()
    solver = pyo.SolverFactory("gurobi_persistent")
    m, results, solver = _solve_unit_commitment(m, solver, mipgap, timelimit, False, False,
                                                {"Threads": 1}, None, False)
    t2 = time.perf_counter()
    gm = solver._solver_model
    nbin = sum(1 for v in m.component_data_objects(pyo.Var, descend_into=True)
               if v.domain is pyo.Binary or v.domain == pyo.Binary)
    return {"build_s": t1 - t0, "solve_s": t2 - t1, "gap": gm.MIPGap, "obj": gm.ObjVal,
            "n_binary": gm.NumBinVars, "n_binary_pyomo": nbin, "status": int(gm.Status),
            "n_ctg_in_model": len(_model_contingencies(m))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="activsg2000_v12_levfull")
    p.add_argument("--day", required=True)
    p.add_argument("--hours", type=int, default=24)
    p.add_argument("--timelimit", type=float, default=900.0)
    p.add_argument("--variants", default="a,b,c")
    a = p.parse_args()
    case = get_case(a.case)
    snaps = day_snapshots(a.day, a.hours)
    outdir = case.results_dir / "uc_timing"
    outdir.mkdir(parents=True, exist_ok=True)
    hb = hourly_baseline(case, snaps)
    summ = {"day": a.day, "hours": len(snaps), "hourly_setup_s": hb["setup_s"],
            "hourly_solve_s": hb["solve_s"], "hourly_solve_sum_s": float(np.sum(hb["solve_s"])),
            "hourly_setup_sum_s": float(np.sum(hb["setup_s"])), "n_ctg_hourly": len(hb["ctgs"])}
    print({k: v for k, v in summ.items() if "sum" in k or k == "n_ctg_hourly"}, flush=True)
    ctgs = {"a": [], "b": sorted(hb["ctgs"]), "c": sorted(json.loads(Path(case.case_file).read_text())["elements"]["contingency"])}
    for v in a.variants.split(","):
        md = uc_model_data(case, snaps, ctgs[v])
        summ[f"uc_{v}"] = solve_uc(md, a.timelimit)
        r = summ[f"uc_{v}"]
        r["factor_solve"] = r["solve_s"] / summ["hourly_solve_sum_s"]
        r["factor_with_setup"] = (r["build_s"] + r["solve_s"]) / (
            summ["hourly_solve_sum_s"] + summ["hourly_setup_sum_s"])
        print(v, r, flush=True)
        (outdir / f"{a.day}_{len(snaps)}h.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
