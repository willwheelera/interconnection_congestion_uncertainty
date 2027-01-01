"""One full-day unit commitment (binary on/off, start-up cost, min up/down, p_min) with base-case limits only, timed.

MIP (gap 0.1%), then fixed commitment and an LP for prices.  Writes <results>/uc_day/<date>_{summary.json,lam.csv,commit.csv}.

Usage:  uv run python -m src.sweeps.uc_day_run --case texas2k_series25 --date 2025-08-20 [--timelimit 1200]
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.cases.registry import DATA, get_case
from src.cases.texas.convert_model import build_contingencies
from src.cases.texas.series25_batteries import battery_keys, mora_scale_factor
from src.model.relief import GENFUEL_GROUP
from src.model.reserves import quick_start_units, requirement_mw
from src.sweeps.battery_day import storage_element
from src.sweeps.first_look_hours import base_only_case
from src.sweeps.series25_battery_days import pick_days
from src.sweeps.series25_price_check import ercot_hourly
from src.sweeps.uc_timing_check import uc_model_data
from src.sweeps.uc_day_screen import screened_record
from src.sweeps.uc_vs_dispatch import add_relief_to_uc, solve_uc_priced


def contingency_set(md, spec: str) -> dict:
    """Contingency dict for the day model: "none" -> {}; "all" -> one outage per non-bridge branch of md;
    otherwise a JSON file holding a list of branch names (each a single-branch outage)."""
    if spec == "none":
        return {}
    if spec == "all":
        return build_contingencies(md)
    names = json.loads(Path(spec).read_text())
    return {n: {"branch_contingency": n} for n in names}


def uc_day_model(case, snaps, battery_scale: float = 1.0, coal_scale: str = "none", date: str = "",
                 contingencies: str = "none"):
    """(md, battery keys): day model, MWH generators as storage elements (power and energy times battery_scale),
    relief at every load bus, commitment free, contingencies as in contingency_set."""
    md = uc_model_data(case, snaps, [])
    md.data["elements"]["contingency"] = contingency_set(md, contingencies)
    gens = md.data["elements"]["generator"]
    keys = battery_keys(gens)
    if coal_scale == "ercot-day":
        scale_coal(gens, coal_scale_factor(gens, date))
    stor = md.data["elements"].setdefault("storage", {})
    for k in keys:
        stor[f"bat_{k}"] = storage_element(gens[k]["bus"], battery_scale * float(gens.pop(k)["p_max"]))
    for g in gens.values():
        if g["p_cost"]["cost_curve_type"] == "polynomial":
            assert g["p_cost"]["values"].pop("3", 0.0) == 0.0
    add_relief_to_uc(md, case)
    return md, keys


def coal_scale_factor(gens, date: str) -> float:
    """Daily maximum of hourly ERCOT online coal HSL (MW, supply_compare_288.csv) over the case's total coal pmax (MW)."""
    c = pd.read_csv(DATA.parent / "results" / "texas2k_series25" / "uc_day" / "supply_compare_288.csv")
    hsl = c.loc[c["date"] == date, "hsl_online_ercot_coal"].max()
    return float(hsl / sum(g["p_max"] for g in gens.values() if g.get("src_fuel") == "coal"))


def scale_coal(gens, f: float) -> None:
    """Scale every coal unit in place by f: p_max, p_min, cost breakpoints (MW and cost, so $/MWh is kept), start-up cost, ramps, initial output."""
    for g in gens.values():
        if g.get("src_fuel") != "coal":
            continue
        for k in ("p_max", "p_min", "ramp_up_60min", "ramp_down_60min", "startup_capacity", "shutdown_capacity", "initial_p_output"):
            g[k] = g[k] * f
        if g["p_cost"]["cost_curve_type"] == "piecewise":
            g["p_cost"]["values"] = [(x * f, c * f) for x, c in g["p_cost"]["values"]]
        g["startup_cost"] = [[h, c * f] for h, c in g["startup_cost"]]


def active_ctg_per_hour(rows, T) -> list[int]:
    """Number of post-contingency limit rows with nonzero dual in each hour 0..T-1; rows are (hour, "ctg:..."/"base:...", dual)."""
    n = np.zeros(T, dtype=int)
    for h, c, _ in rows:
        n[h] += c.startswith("ctg:")
    return n.tolist()


def commitment_by_hour(on, gens, T) -> pd.DataFrame:
    """(T, 4) DataFrame: committed units and committed pmax (MW) of all generators and of thermal ones
    (not wind/solar, not relief generators), per hour; EGRET periods are 1..T."""
    rows = [(g, t, v) for (g, t), v in on.items() if not g.startswith("lostload_")]
    df = pd.DataFrame(rows, columns=["g", "t", "on"])
    pm = df.g.map(lambda g: float(np.max(gens[g]["p_max"]["values"] if isinstance(gens[g]["p_max"], dict) else gens[g]["p_max"])))
    df["mw"] = df.on * pm
    df["th"] = ~df.g.map(lambda g: gens[g].get("fuel_group") in GENFUEL_GROUP.values())
    th = df[df.th].groupby("t").agg(thermal_units=("on", "sum"), thermal_gw=("mw", lambda x: x.sum() / 1e3))
    al = df.groupby("t").agg(units=("on", "sum"), mw=("mw", "sum"))
    return al.join(th).reindex(range(1, T + 1)).reset_index(drop=True)


def supply_by_hour(md, res, T) -> pd.DataFrame:
    """(T, k) DataFrame, MW per hour: load, committed pmax and output of thermal fuels (ng, coal, nuclear, dfo),
    other non-wind/solar units (wood, hydro, other), wind+solar output, relief generators, net battery discharge.
    Dispatch is converted from per unit to MW. Committed pmax is the on-status times pmax (for any unit, not output)."""
    gens = md.data["elements"]["generator"]
    load = np.sum([l["p_load"]["values"] for l in md.data["elements"]["load"].values()], axis=0)
    base = md.data["system"]["baseMVA"]
    df = pd.DataFrame([(g, t, v * base) for (g, t), v in res["pg"].items()], columns=["g", "t", "pg"])
    df["on"] = [res["on"].get((g, t), 1) for g, t in zip(df.g, df.t)]
    fuel = df.g.map(lambda g: "relief" if g.startswith("lostload_") else
                    {"Wind": "wind", "Solar": "solar"}.get(gens[g].get("fuel_group"), gens[g].get("src_fuel")))
    df["fuel"] = fuel
    pm = df.g.map(lambda g: 0.0 if g.startswith("lostload_") else float(np.max(gens[g]["p_max"]["values"] if isinstance(gens[g]["p_max"], dict) else gens[g]["p_max"])))
    df["pmax_on"] = df.on * pm
    out = df.pivot_table(index="t", columns="fuel", values="pg", aggfunc="sum").add_prefix("out_")
    cap = df.pivot_table(index="t", columns="fuel", values="pmax_on", aggfunc="sum").add_prefix("pmax_")
    t = pd.DataFrame({"load_mw": load[:T]}, index=range(1, T + 1))
    b = (base * pd.Series(res["batt"])).groupby(level=1).sum().rename("batt_net_mw")
    return t.join(out).join(cap).join(b).reset_index(drop=True)


def unit_tables(md, res, T) -> tuple[pd.DataFrame, dict]:
    """Per unit-hour (g, t, on, pg_mw) of all non-relief generators, and {g: {fuel, p_min, p_max, p_cost}} for the same units."""
    gens = md.data["elements"]["generator"]
    base = md.data["system"]["baseMVA"]
    df = pd.DataFrame([(g, t, base * v) for (g, t), v in res["pg"].items() if not g.startswith("lostload_")], columns=["g", "t", "pg_mw"])
    df["on"] = [res["on"].get((g, t), 1) for g, t in zip(df.g, df.t)]
    mx = lambda v: float(np.max(v["values"] if isinstance(v, dict) else v))
    info = {g: {"fuel": gens[g].get("src_fuel"), "fuel_group": gens[g].get("fuel_group"), "p_min": mx(gens[g]["p_min"]),
                "p_max": mx(gens[g]["p_max"]), "p_cost": gens[g]["p_cost"]["values"]} for g in df.g.unique()}
    return df, info


def batt_table(md, res) -> pd.DataFrame:
    """Per storage element and period t (EGRET 1..T): bus, charge_mw, discharge_mw, soc_mwh of the priced LP."""
    base = md.data["system"]["baseMVA"]
    stor = md.data["elements"]["storage"]
    df = pd.DataFrame([(s, t, base * res["batt_in"][s, t], base * v, res["soc"][s, t] * stor[s]["energy_capacity"]) for (s, t), v in res["batt_out"].items()],
                      columns=["storage", "t", "charge_mw", "discharge_mw", "soc_mwh"])
    df.insert(1, "bus", df.storage.map(lambda s: stor[s]["bus"]))
    return df


def lmp_table(res) -> pd.DataFrame:
    """EGRET bus LMPs ($/MWh) of the priced LP: one row per hour 0..T-1, one float32 column per bus."""
    return pd.DataFrame(np.asarray(res["lmp"], dtype=np.float32), columns=res["buses"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("--date", required=True)
    p.add_argument("--timelimit", type=float, default=1200.0)
    p.add_argument("--battery-scale", choices=["none", "mora"], default="none",
                   help="mora: scale all batteries by the month's MORA storage MW / total MWH pmax")
    p.add_argument("--coal-scale", choices=["none", "ercot-day"], default="none",
                   help="ercot-day: scale coal units so the fleet pmax equals the day's maximum ERCOT online coal HSL")
    p.add_argument("--contingencies", default="none",
                   help="none | all (every non-bridge N-1 branch outage, enforced lazily) | JSON file of branch names")
    p.add_argument("--reserves", choices=["none", "ercot"], default="none",
                   help="ercot: hourly up-reserve requirement from ERCOT's DAM AS plan (src/model/reserves.py)")
    p.add_argument("--tag", default="", help="suffix of output file names, e.g. _B")
    a = p.parse_args()
    t0 = time.perf_counter()
    case = get_case(a.case)
    out = case.results_dir / "uc_day"
    out.mkdir(parents=True, exist_ok=True)
    case = base_only_case(case, out, 0.0)
    snaps = pick_days(case)[a.date]
    scale = mora_scale_factor(case, pd.Timestamp(a.date).month) if a.battery_scale == "mora" else 1.0
    md, keys = uc_day_model(case, snaps, scale, a.coal_scale, a.date, a.contingencies)
    print(f"model built {time.perf_counter() - t0:.0f}s, {len(md.data['elements']['generator'])} generators, "
          f"{len(keys)} batteries", flush=True)
    reserves = None
    if a.reserves == "ercot":
        quick = quick_start_units(md.data["elements"]["generator"])
        reserves = (*requirement_mw(a.date, len(snaps)), quick)
        print(f"reserves: {len(quick)} quick-start units, {sum(md.data['elements']['generator'][k]['p_max'] for k in quick):.0f} MW", flush=True)
    res = solve_uc_priced(md, a.timelimit, reserves=reserves)
    wall = time.perf_counter() - t0
    com = commitment_by_hour(res["on"], md.data["elements"]["generator"], len(snaps))
    lam = pd.Series(res["lam"], name="lam")
    e = ercot_hourly()[a.date].reset_index(drop=True)
    rec = screened_record(a.date, res["mip_monitored"], res["lp_monitored"], res["rows"])
    (out / f"{a.date}{a.tag}_screened.json").write_text(json.dumps(rec))
    summ = {"date": a.date, "battery_scale": scale, "coal_scale": a.coal_scale, "contingencies": a.contingencies, "reserves": a.reserves,
            "reserve_slack_max_mw": None if res["reserves"] is None else {"online": res["reserves"].slack_online_mw.max(), "total": res["reserves"].slack_total_mw.max()},
            "n_contingencies": len(md.data["elements"]["contingency"]), "wall_s": wall, "mip_s": res["mip_s"], "lp_s": res["lp_s"], "mip_gap": res["mip_gap"],
            "mip_status": res["mip_status"], "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
            "units_min": int(com.units.min()), "units_max": int(com.units.max()),
            "lam_min": lam.min(), "lam_med": lam.median(), "lam_max": lam.max(),
            "ercot_min": e.min(), "ercot_med": e.median(), "ercot_max": e.max(), "n_capped": res["n_capped"],
            "active_ctg_rows_per_hour": active_ctg_per_hour(res["rows"], len(snaps)), "mip_rounds": res["mip_rounds"], "mip_rows_added": res["mip_rows_added"],
            "audit": res["audit"], "n_screened_contingencies": len(rec["contingencies"]),
            "n_screened_rows": rec["n_rows"], "n_screened_binding_rows": rec["n_binding_rows"],
            "lp_rounds": res["lp_rounds"], "lp_rows_added": res["lp_rows_added"], "thermal_gw_min": com.thermal_gw.min(),
            "thermal_gw_max": com.thermal_gw.max(),
            "capped_rows": [(h, c, round(d)) for h, c, d in res["rows"] if abs(d) >= 0.999 * md.data["system"]["transmission_flow_violation_cost"]]}
    (out / f"{a.date}{a.tag}_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    supply_by_hour(md, res, len(snaps)).to_csv(out / f"{a.date}{a.tag}_supply.csv", index_label="hour")
    ud, info = unit_tables(md, res, len(snaps))
    ud.to_csv(out / f"{a.date}{a.tag}_unit_commit.csv", index=False)
    batt_table(md, res).to_csv(out / f"{a.date}{a.tag}_batt.csv", index=False)
    if res["reserves"] is not None:
        res["reserves"].to_csv(out / f"{a.date}{a.tag}_reserves.csv", index_label="hour")
    lmp_table(res).to_parquet(out / f"{a.date}{a.tag}_lmp.parquet")
    (out / f"{a.date}{a.tag}_unit_curves.json").write_text(json.dumps(info, default=float))
    pd.DataFrame({"lam": lam, "ercot": e, **com}).to_csv(out / f"{a.date}{a.tag}_lam_commit.csv", index_label="hour")
    print(json.dumps(summ, default=float), flush=True)


if __name__ == "__main__":
    main()
