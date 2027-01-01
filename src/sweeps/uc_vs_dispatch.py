"""Congestion duals from a 24 h unit commitment vs the hourly dispatch model, per build and day.

For each (build, day): solve the 24 h EGRET unit commitment (all contingencies, lazily), fix the
commitment binaries, re-solve as an LP and read the line-limit duals (mu) and LMPs; then solve
the same 24 hours with the hourly SCDCOPF used by the main run.  Both models see the same queue
build (law mrf_cobuild_r010 draws of the main run, or the no-build case), same zone loads and
queue renewable derating.  The UC has no ORDC relief generators (the dispatch model has them).

Selection rules (printed at start, saved in <out>/selection.json):
  builds: 'none' plus n_builds draws of main_run/<law>/draws.npy.  Score of a draw = mean over the
          main run's hours of |mu| on the large-price constraints ctg:10:9 and ctg:10:90; round(0.4 n)
          builds are drawn at random from the top quartile of that score, the rest at random from
          the other draws (seeded).
  days:   2025-08-18 (peak); the complete day outside Jun-Sep with the largest total |mu| in the
          no-build full-year hour screen; the complete day whose total |mu| is closest to the median.

Output (<out>), one file per (build, day), tag b<build>_<day>:
    mu/<tag>.parquet      model, hour (0-23), constraint, mu (signed, $/MW; binding only)
    lmp/<tag>.parquet     model, hour, bus, lmp ($/MWh), lam per hour in lam/<tag>.parquet
    commit/<tag>.parquet  generator, hour, on (UC commitment of non-fixed units)
    meta/<tag>.json       times, memory, MIP gap, objective, dispatch load shed
    selection.json        builds (indices, bit vectors, scores) and days

Usage:
    uv run python -m src.sweeps.uc_vs_dispatch --case activsg2000_v12_levfull --days auto \
        --n-builds 10 --workers 4
"""

import argparse
import dataclasses
import json
import math
import multiprocessing as mp
import resource
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo
import egret.common.lazy_ptdf_utils as lpu
from egret.models.unit_commitment import (create_tight_unit_commitment_model,
                                          _solve_unit_commitment)
from egret.model_library.unit_commitment.uc_utils import SlackType

from src.cases import registry
from src.model.dropped_flows import TOL, DroppedFlowCheck
from src.model.reserves import add_reserves, reserve_table
from src.model.relief import GENFUEL_GROUP, RENEWABLE_OFFER, ordc_relief_curve
from src.model.scdcopf import MAX_VIOLATIONS_PER_ITERATION, build_persistent
from src.sweeps.uc_day_screen import audit_unmodeled, monitored_rows
from src.sweeps.uc_timing_check import day_snapshots, uc_model_data

SEED = 20251001
PEAK_DAY = "2025-08-18"
LARGE_CONSTRAINTS = ("ctg:10:9", "ctg:10:90")
LAW = "mrf_cobuild_r010"
SUMMER = (6, 7, 8, 9)
MU_MIN = 1e-6
MAX_PASSES = 20


def select_builds(case, n_builds, seed=SEED):
    """(draw indices (n,), scores (200,)) of the draws used, per the build rule in the module doc."""
    run = case.results_dir / "main_run" / LAW
    mu = pd.read_parquet(run / "mu_cache.parquet")
    n_draws = len(np.load(run / "draws.npy"))
    big = mu[mu.constraint.isin(LARGE_CONSTRAINTS)]
    score = (big.assign(a=big.mu.abs()).groupby("draw").a.sum()
             .reindex(range(n_draws), fill_value=0.0) / mu.hour.nunique()).to_numpy()
    rng = np.random.default_rng(seed)
    top = np.flatnonzero(score >= np.quantile(score, 0.75))
    n_high = round(0.4 * n_builds)
    pick_high = rng.choice(top, n_high, replace=False)
    rest = np.setdiff1d(np.arange(n_draws), top)
    pick_rest = rng.choice(rest, n_builds - n_high, replace=False)
    return np.concatenate([pick_high, pick_rest]), score


def select_days(case):
    """[peak, high-congestion non-summer, ordinary] day strings from the no-build full-year screen."""
    f = case.results_dir / "hour_screen_2025_full" / "mu_cache.parquet"
    mu = pd.read_parquet(f)
    mu = mu[mu.config == "none"]
    h = mu.assign(a=mu.mu.abs()).groupby("hour").a.sum()
    h.index = pd.to_datetime(h.index)
    day = h.groupby(h.index.strftime("%Y-%m-%d")).agg(["sum", "count"])
    day = day[day["count"] == 24]["sum"]
    month = pd.to_datetime(day.index).month
    high = day[~np.isin(month, SUMMER)].idxmax()
    rest = day.drop([PEAK_DAY, high], errors="ignore")
    ordinary = (rest - day.median()).abs().idxmin()
    return [PEAK_DAY, high, ordinary]


def private_dispatch_case(case):
    """The case with the main run's grown screened set for the hourly dispatch model."""
    run = case.results_dir / "main_run" / LAW
    return dataclasses.replace(case, paths={**case.paths, "screened": run / "screened.json",
                                            "contingencies": run / "contingencies.json"})


def add_queue_to_uc(md, case, snaps, bits):
    """Add built queue projects as fixed-on thermal units with hourly renewable derating."""
    gens = md.data["elements"]["generator"]
    base_mva = md.data["system"]["baseMVA"]
    T = len(snaps)
    for on, c in zip(bits, case.candidates()):
        if not on:
            continue
        cf = np.array([(s.get("renewable_cf") or {}).get(c.get("fuel"), 1.0) for s in snaps])
        pmax = c["capacity_mw"] * cf
        gens[f"queue_{c['id']}"] = {
            "bus": c["bus"], "generator_type": "thermal", "in_service": True, "fuel": "C",
            "p_min": 0.0, "p_max": {"data_type": "time_series", "values": pmax.tolist()},
            "p_cost": {"data_type": "cost_curve", "cost_curve_type": "polynomial",
                       "values": {"0": 0.0, "1": RENEWABLE_OFFER if c.get("fuel") in GENFUEL_GROUP.values() else c["cost"], "2": 0.0}},
            "ramp_up_60min": c["capacity_mw"], "ramp_down_60min": c["capacity_mw"],
            "startup_capacity": 0.0, "shutdown_capacity": 0.0, "min_up_time": 1, "min_down_time": 1,
            "initial_status": 24, "initial_p_output": 0.0, "startup_cost": [[1, 0.0]],
            "shutdown_cost": 0.0, "fixed_commitment": 1}


def add_relief_to_uc(md, case):
    """Add the dispatch model's ORDC relief generator at every load bus, per hour, as in add_lostload_generators_ordc."""
    gens = md.data["elements"]["generator"]
    r = case.recipe
    for name, load in md.data["elements"]["load"].items():
        cap = np.asarray(load["p_load"]["values"], dtype=float)
        if cap.max() <= 0.0:
            continue
        gens[f"lostload_{name}"] = {
            "bus": load["bus"], "generator_type": "thermal", "in_service": True, "fuel": "C",
            "p_min": 0.0, "p_max": {"data_type": "time_series", "values": cap.tolist()},
            "p_cost": {"data_type": "time_series",
                       "values": [ordc_relief_curve(c, r.ordc_min, r.ordc_max, r.ordc_blocks) for c in cap]},
            "ramp_up_60min": float(cap.max()), "ramp_down_60min": float(cap.max()),
            "startup_capacity": 0.0, "shutdown_capacity": 0.0, "min_up_time": 1, "min_down_time": 1,
            "initial_status": 24, "initial_p_output": 0.0, "startup_cost": [[1, 0.0]],
            "shutdown_cost": 0.0, "fixed_commitment": 1}


def load_dispatch(src, tag):
    """Dispatch result of an earlier run, in the dict layout of solve_dispatch_day."""
    mu = pd.read_parquet(Path(src) / "mu" / f"{tag}.parquet").query("model == 'dispatch'")
    lmp = pd.read_parquet(Path(src) / "lmp" / f"{tag}.parquet").query("model == 'dispatch'")
    lam = pd.read_parquet(Path(src) / "lam" / f"{tag}.parquet")
    buses = list(lmp.bus.unique())
    return {"rows": list(zip(mu.hour, mu.constraint, mu.mu)), "lam": lam.dispatch.to_numpy(),
            "lmp": lmp.lmp.to_numpy().reshape(len(lam), len(buses)), "buses": buses,
            "shed": np.array(json.loads((Path(src) / "meta" / f"{tag}.json").read_text())["dispatch_shed_mw"])}


def uc_duals(m, t_index, base_mva):
    """(mu rows (hour, constraint, signed dual), lam (T,), lmp (T, n_bus), buses) from a solved LP.

    EGRET's UC works in per-unit power, so duals are divided by base_mva to give $/MW and $/MWh."""
    rows, lam, lmps = [], [], []
    for h, t in enumerate(t_index):
        b = m.TransmissionBlock[t]
        for bn, con in b.ineq_pf_branch_thermal_bounds.items():
            d = (m.dual.get(con, 0.0) or 0.0) / base_mva
            if abs(d) > MU_MIN:
                rows.append((h, f"base:{bn}", d))
        for (cn, bn), con in b.ineq_pf_contingency_branch_thermal_bounds.items():
            d = (m.dual.get(con, 0.0) or 0.0) / base_mva
            if abs(d) > MU_MIN:
                rows.append((h, f"ctg:{cn}:{bn}", d))
        lam.append(float(m.dual[b.eq_p_balance]) / base_mva)
        lmps.append(b._PTDF.calculate_LMP(b, m.dual, b.eq_p_balance) / base_mva)
    return rows, np.array(lam), np.array(lmps), list(b._PTDF.buses_keys)


def solve_uc_priced(md, timelimit, fix_on=None, reserves=None):
    """MIP with enforced base and contingency rows, then fixed binaries and an enforced LP for duals.

    fix_on: optional {(generator, period): 0/1}; UnitOn of those units is fixed before the MIP.
    reserves: optional (online_mw (T,), total_mw (T,), quick-start generator names), see src.model.reserves; result["reserves"] is the hourly table."""
    t0 = time.perf_counter()
    if reserves is not None:
        md.data["system"]["reserve_requirement"] = {"data_type": "time_series", "values": [0.0] * len(md.data["system"]["time_keys"])}
    m = create_tight_unit_commitment_model(md, slack_type=SlackType.TRANSMISSION_LIMITS)
    m._ptdf_options["max_violations_per_iteration"] = MAX_VIOLATIONS_PER_ITERATION
    if reserves is not None:
        add_reserves(m, md, *reserves)
    for key, v in m.UnitOn.items():
        if fix_on is not None and key in fix_on:
            v.fix(fix_on[key])
    solver = pyo.SolverFactory("gurobi_persistent")
    m, _, solver = _solve_unit_commitment(m, solver, 0.001, timelimit, False, False,
                                          {"Threads": 1}, None, False)
    t_index = list(m.TimePeriods)
    vars_to_load = [v for t in t_index for v in m.TransmissionBlock[t].p_nw.values()]
    mip_rounds, mip_rows = enforce_uc_rows(m, md, solver, vars_to_load)
    mip_monitored = monitored_rows(m)
    solver.load_vars()
    gm = solver._solver_model
    t1 = time.perf_counter()
    mip = {"mip_gap": gm.MIPGap, "mip_obj": gm.ObjVal, "mip_status": int(gm.Status)}
    on = {(g, t): round(v.value) for (g, t), v in m.UnitOn.items()}
    lpu.uc_instance_binary_relaxer(m, solver)
    for iv in lpu._binary_var_generator(m):
        for v in iv.values():
            v.fix(round(v.value))
            solver.update_var(v)
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    solver.solve(m, tee=False, load_solutions=False)
    solver.load_vars(vars_to_load)
    lp_rounds, lp_rows = enforce_uc_rows(m, md, solver, vars_to_load)
    solver.load_vars()
    solver.load_duals()
    rows, lam, lmp, buses = uc_duals(m, t_index, md.data["system"]["baseMVA"])
    lp_monitored = monitored_rows(m)
    audit = audit_unmodeled(m) if md.data["elements"]["contingency"] else None   # the audit needs at least one contingency
    n_capped = sum(abs(r[2]) >= 0.999 * md.data["system"]["transmission_flow_violation_cost"] for r in rows)
    pg = {k: pyo.value(v) for k, v in m.PowerGenerated.items()}
    batt = {k: pyo.value(m.PowerOutputStorage[k] - m.PowerInputStorage[k]) for k in m.PowerOutputStorage}
    batt_out = {k: pyo.value(v) for k, v in m.PowerOutputStorage.items()}
    batt_in = {k: pyo.value(v) for k, v in m.PowerInputStorage.items()}
    soc = {k: pyo.value(v) for k, v in m.SocStorage.items()}
    return {"batt_out": batt_out, "batt_in": batt_in, "soc": soc, "rows": rows, "mip_monitored": mip_monitored, "lp_monitored": lp_monitored, "audit": audit,
            "lam": lam, "lmp": lmp, "buses": buses, "on": on, "pg": pg, "batt": batt, "lp_obj": gm.ObjVal,
            "enforce_rounds": mip_rounds + lp_rounds, "mip_rounds": mip_rounds, "mip_rows_added": mip_rows,
            "lp_rounds": lp_rounds, "lp_rows_added": lp_rows, "n_capped": int(n_capped),
            "reserves": reserve_table(m, md) if reserves is not None else None,
            "mip_s": t1 - t0, "lp_s": time.perf_counter() - t1, **mip}


def violated_rows(b, check, cap=MAX_VIOLATIONS_PER_ITERATION):
    """Unmonitored violated rows of hour block `b`: (base index set, (ctg, branch index) set).

    Every overloaded branch of every contingency and every overloaded base branch is a
    candidate; the `cap` with the largest overflow (pu) are returned."""
    ptdf = b._PTDF
    index = ptdf.branchname_to_index_masked_map
    cand = []
    flow = np.abs(ptdf.calculate_masked_PFV(b)[0])
    over = flow - ptdf.branch_limits_array_masked
    base_monitored = set(b._idx_monitored)
    for i in np.flatnonzero(over > TOL):
        if i not in base_monitored:
            cand.append((float(over[i]), "base", int(i)))
    monitored = set(b._contingencies_monitored)
    for cn, bn, f, lim in check.violations(b, every=True):
        if (cn, index[bn]) not in monitored:
            cand.append((f - lim, "ctg", (cn, index[bn])))
    cand.sort(key=lambda c: -c[0])
    top = cand[:cap]
    return {c[2] for c in top if c[1] == "base"}, {c[2] for c in top if c[1] == "ctg"}


def enforce_uc_rows(m, md, solver, vars_to_load):
    """Add violated base and post-contingency rows in every hour and re-solve until none is left.

    EGRET's lazy loop only checks contingencies in an hour with no base violations; with soft
    base limits that gate stays shut.  Returns (rounds that added rows, total rows added)."""
    checks, total = {}, 0
    for npass in range(MAX_PASSES):
        added = 0
        for t in m.TimePeriods:
            b = m.TransmissionBlock[t]
            check = checks.setdefault(id(b._PTDF), DroppedFlowCheck(b._PTDF, set(b._PTDF.contingencies)))
            base, ctg = violated_rows(b, check)
            if base or ctg:
                lpu.add_violations(lpu._LazyViolations(base, set(), ctg), lpu._CalculatedFlows(),
                                   b, md, solver, m._ptdf_options, b._PTDF, time=t)
                added += len(base) + len(ctg)
        if not added:
            return npass, total
        total += added
        solver.solve(m, tee=False, load_solutions=False)
        solver.load_vars(vars_to_load)
    raise RuntimeError(f"transmission limits still violated after {MAX_PASSES} rounds")


def solve_dispatch_day(case, snaps, bits):
    """Hourly SCDCOPF at each snapshot.  Returns mu rows, lam (T,), lmp (T, n_bus), buses, shed."""
    rows, lam, lmps, shed = [], [], [], []
    for h, s in enumerate(snaps):
        pm = build_persistent(case, s, threads=1, relief_buses=case.relief_buses())
        pm.solve(bits)
        rows += [(h, k, v) for k, v in pm.signed_mu.items()]
        lam.append(pm.lam)
        lmps.append(pm.m._PTDF.calculate_LMP(pm.m, pm.m.dual, pm.m.eq_p_balance) / pm.base_mva)
        shed.append(pm.load_shed())
        buses = list(pm.m._PTDF.buses_keys)
    return {"rows": rows, "lam": np.array(lam), "lmp": np.array(lmps), "buses": buses,
            "shed": np.array(shed)}


def write_outputs(out, tag, uc, dp, meta):
    """Write the mu, lmp, lam, commit and meta files of one (build, day)."""
    mu = pd.concat([pd.DataFrame(r["rows"], columns=["hour", "constraint", "mu"]).assign(model=k)
                    for k, r in (("uc", uc), ("dispatch", dp))])
    lmp = pd.concat([pd.DataFrame({"model": k, "hour": np.repeat(np.arange(len(r["lam"])), len(r["buses"])),
                                   "bus": np.tile(r["buses"], len(r["lam"])),
                                   "lmp": r["lmp"].ravel().astype("float32")})
                     for k, r in (("uc", uc), ("dispatch", dp))])
    lam = pd.DataFrame({"hour": np.arange(len(uc["lam"])), "uc": uc["lam"], "dispatch": dp["lam"]})
    commit = pd.DataFrame([(g, t - 1, v) for (g, t), v in uc["on"].items()],
                          columns=["generator", "hour", "on"])
    for name, df in (("mu", mu), ("lmp", lmp), ("lam", lam), ("commit", commit)):
        df.to_parquet(out / name / f"{tag}.parquet")
    (out / "meta" / f"{tag}.json").write_text(json.dumps(meta))


def run_one(case_name, bits, day, tag, out, timelimit, relief_from=None):
    """Worker: one (build, day).  Skipped if its meta file exists."""
    out = Path(out)
    if (out / "meta" / f"{tag}.json").exists():
        return tag, None
    case = registry.get(case_name)
    snaps = day_snapshots(day, 24)
    bits = np.asarray(bits)
    ctg = sorted(json.loads(Path(case.case_file).read_text())["elements"]["contingency"])
    t0 = time.perf_counter()
    md = uc_model_data(case, snaps, ctg)
    add_queue_to_uc(md, case, snaps, bits)
    if relief_from:
        add_relief_to_uc(md, case)
    uc = solve_uc_priced(md, timelimit)
    rss_uc = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    t1 = time.perf_counter()
    dp = (load_dispatch(relief_from, tag) if relief_from
          else solve_dispatch_day(private_dispatch_case(case), snaps, bits))
    t2 = time.perf_counter()
    meta = {"tag": tag, "day": day, "n_built": int(bits.sum()), "uc_s": t1 - t0,
            "dispatch_s": t2 - t1, "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
            "rss_after_uc_gb": rss_uc, "mip_s": uc["mip_s"], "lp_s": uc["lp_s"], "n_capped": uc["n_capped"],
            "enforce_rounds": uc["enforce_rounds"], "enforce_rows": uc["mip_rows_added"] + uc["lp_rows_added"],
            "mip_rounds": uc["mip_rounds"], "lp_rounds": uc["lp_rounds"],
            "mip_gap": uc["mip_gap"], "mip_obj": uc["mip_obj"], "lp_obj": uc["lp_obj"],
            "dispatch_shed_mw": dp["shed"].tolist(), "n_ctg_uc": len(ctg)}
    write_outputs(out, tag, uc, dp, meta)
    return tag, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="activsg2000_v12_levfull")
    ap.add_argument("--days", default="auto", help="'auto' or comma list of YYYY-MM-DD")
    ap.add_argument("--n-builds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--timelimit", type=float, default=900.0)
    ap.add_argument("--limit-tasks", type=int, default=None, help="only the first k (build, day) tasks")
    ap.add_argument("--out", default=None)
    ap.add_argument("--relief-from", default=None,
                    help="earlier run dir: add ORDC relief to the UC and reuse that run's dispatch results")
    a = ap.parse_args()
    case = registry.get(a.case)
    out = Path(a.out) if a.out else case.results_dir / "uc_vs_dispatch"
    for d in ("mu", "lmp", "lam", "commit", "meta"):
        (out / d).mkdir(parents=True, exist_ok=True)
    days = select_days(case) if a.days == "auto" else a.days.split(",")
    idx, score = select_builds(case, a.n_builds)
    draws = np.load(case.results_dir / "main_run" / LAW / "draws.npy")
    builds = {"none": np.zeros(case.ngen, dtype=np.int8), **{f"d{i}": draws[i] for i in idx}}
    (out / "selection.json").write_text(json.dumps({
        "seed": SEED, "days": days, "builds": {k: v.tolist() for k, v in builds.items()},
        "draw_scores": {f"d{i}": float(score[i]) for i in idx}, "score_q75": float(np.quantile(score, 0.75))}))
    print(f"days {days}; builds none + draws {idx.tolist()} (scores {np.round(score[idx], 1).tolist()}, "
          f"q75 {np.quantile(score, 0.75):.1f}); seed {SEED}", flush=True)
    tasks = [(k, d) for d in days for k in builds][:a.limit_tasks]
    t0, done = time.time(), 0
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        futs = [ex.submit(run_one, a.case, builds[k].tolist(), d, f"{k}_{d}", str(out), a.timelimit, a.relief_from)
                for k, d in tasks]
        for f in as_completed(futs):
            tag, meta = f.result()
            done += 1
            el = time.time() - t0
            info = "skipped" if meta is None else (
                f"uc {meta['uc_s']:.0f}s (mip {meta['mip_s']:.0f}) dispatch {meta['dispatch_s']:.0f}s "
                f"gap {meta['mip_gap']:.4f} rss {meta['peak_rss_gb']:.1f}GB")
            print(f"  {done}/{len(tasks)} {tag}: {info}  elapsed {el / 60:.1f} min  "
                  f"eta {el / done * (len(tasks) - done) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
