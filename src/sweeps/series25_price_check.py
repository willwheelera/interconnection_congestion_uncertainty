"""Why full-day system prices differ from ERCOT: hourly supply accounting and, optionally, one solved day's relief.

Reads <results>/battery_days/<date>_lam.parquet (series25_battery_days) and data/ercot/rtm_spp_hubavg_2025.parquet.
Writes to <results>/price_check/:
  lam_vs_ercot.csv     one row per solved day: model lam and ERCOT hub average, min/median/max ($/MWh)
  supply_<date>.csv    per hour: ERCOT and model load, in-service capacity by fuel (wind/solar at their snapshot
                       CF), must-run p_min of the fixed-on units, out-of-service thermal MW, renewable offer
  solved_<date>.csv    (with --solve) per hour: relief MW, curtailed wind+solar MW, thermal output, lam

Usage:  uv run python -m src.sweeps.series25_price_check --case texas2k_series25 --dates 2025-08-20 2025-04-16 [--solve 2025-08-20]
"""
import argparse
import contextlib
import json

import numpy as np
import pandas as pd
import pyomo.environ as pyo

import src.sweeps.battery_day as battery_day
from src.cases.registry import get_case
from src.paths import REPO_ROOT
from src.sweeps.first_look_hours import base_only_case
from src.sweeps.series25_battery_days import pick_days, series25_day_model

ERCOT_HUBAVG = REPO_ROOT / "data" / "ercot" / "rtm_spp_hubavg_2025.parquet"
THERMAL = ("ng", "coal", "nuclear", "dfo", "hydro", "wood")


def ercot_hourly() -> pd.Series:
    """ERCOT hub average SPP by hour-beginning US/Central clock time (naive timestamp index), mean of the 15-min values."""
    e = pd.read_parquet(ERCOT_HUBAVG)
    t = e["Interval Start"].dt.tz_localize(None).dt.floor("h")
    return e.groupby(t)["SPP"].mean()


def lam_vs_ercot(days_dir, ercot) -> pd.DataFrame:
    """One row per solved day: min/median/max of the model lam and of the ERCOT hourly hub average."""
    rows = []
    for f in sorted(days_dir.glob("2025-??-??_lam.parquet")):
        date = f.name[:10]
        lam = pd.read_parquet(f)["lam"]
        e = ercot[str(date)]
        rows.append({"date": date, "lam_min": lam.min(), "lam_med": lam.median(), "lam_max": lam.max(),
                     "ercot_min": e.min(), "ercot_med": e.median(), "ercot_max": e.max(),
                     "hours_lam_ge_400": int((lam >= 400).sum()), "hours_lam_lt_0": int((lam < 0).sum())})
    return pd.DataFrame(rows)


def series_values(x, T) -> np.ndarray:
    """(T,) values of a scalar or EGRET time-series field."""
    return np.asarray(x["values"], dtype=float) if isinstance(x, dict) else np.full(T, float(x))


def supply_table(case, snaps, md, keys) -> pd.DataFrame:
    """Per hour: load, available capacity by fuel, must-run p_min and out-of-service thermal, from the day model md."""
    raw = json.loads(case.case_file.read_text())["elements"]["generator"]
    T = len(snaps)
    load = sum(series_values(l["p_load"], T) for l in md.data["elements"]["load"].values())
    out = {"timestamp": [s["timestamp"] for s in snaps], "ercot_load_mw": [s["total_mw"] for s in snaps],
           "model_load_mw": load}
    gens = md.data["elements"]["generator"]
    fuel = {k: raw[k].get("fuel_group", raw[k]["fuel"]) for k in gens if k in raw}
    for f in ("Wind", "Solar") + THERMAL + ("other",):
        on = [k for k, v in fuel.items() if v == f and gens[k]["in_service"]]
        out[f"{f}_avail_mw"] = sum((series_values(gens[k]["p_max"], T) for k in on), np.zeros(T))
        if f not in ("Wind", "Solar"):
            out[f"{f}_pmin_mw"] = np.full(T, sum(float(gens[k]["p_min"]) for k in on))
    out["battery_mw"] = np.full(T, sum(float(raw[k]["p_max"]) for k in keys))
    out["thermal_out_of_service_mw"] = np.full(T, sum(float(g["p_max"]) for g in raw.values()
                                                      if g["fuel"] in THERMAL and not g["in_service"]))
    offers = {gens[k]["p_cost"]["values"]["1"] for k, v in fuel.items() if v in ("Wind", "Solar")}
    out["renewable_offer"] = np.full(T, min(offers)) if len(offers) == 1 else np.nan
    df = pd.DataFrame(out)
    df["thermal_avail_mw"] = df[[f"{f}_avail_mw" for f in THERMAL]].sum(axis=1)
    df["must_run_mw"] = df[[f"{f}_pmin_mw" for f in THERMAL + ("other",)]].sum(axis=1)
    df["margin_mw"] = df.thermal_avail_mw + df.other_avail_mw + df.Wind_avail_mw + df.Solar_avail_mw \
        + df.battery_mw - df.model_load_mw
    df["surplus_at_pmin_mw"] = df.must_run_mw + df.Wind_avail_mw + df.Solar_avail_mw - df.model_load_mw
    return df


@contextlib.contextmanager
def capture_dispatch(store):
    """While active, solve_day_lp also records each generator's hourly output (MW) in `store` {name: (T,)}.

    solve_day_lp returns no generator dispatch, so its battery_values call (made after the final solution is
    loaded) is wrapped to read the outputs from the model first."""
    orig = battery_day.battery_values

    def wrapped(m, ids, base_mva):
        T = list(m.TimePeriods)
        for g in m.ThermalGenerators:
            store[g] = np.array([pyo.value(m.PowerGenerated[g, t]) for t in T]) * base_mva
        return orig(m, ids, base_mva)

    battery_day.battery_values = wrapped
    try:
        yield
    finally:
        battery_day.battery_values = orig


def solved_table(case, md, keys, quad, sup) -> pd.DataFrame:
    """Solve the day once (as series25_battery_days does) and tabulate relief, renewable and thermal output per hour."""
    store = {}
    with capture_dispatch(store):
        res = battery_day.solve_day_lp(md, keys, quad)
    raw = json.loads(case.case_file.read_text())["elements"]["generator"]
    group = {g: "relief" if g.startswith("lostload_") else raw[g].get("fuel_group", raw[g]["fuel"]) for g in store}
    df = pd.DataFrame({"timestamp": sup.timestamp, "lam": res["lam"], "model_load_mw": sup.model_load_mw})
    for f in ("relief", "Wind", "Solar") + THERMAL + ("other",):
        df[f"{f}_mw"] = sum((store[g] for g in store if group[g] == f), np.zeros(len(df)))
    df["renewable_curtailed_mw"] = sup.Wind_avail_mw + sup.Solar_avail_mw - df.Wind_mw - df.Solar_mw
    df["thermal_above_pmin_mw"] = df[[f"{f}_mw" for f in THERMAL]].sum(axis=1) \
        - sup[[f"{f}_pmin_mw" for f in THERMAL]].sum(axis=1)
    df["bat_net_mw"] = (res["discharge_mw"] - res["charge_mw"]).sum(axis=1)
    return df


def price_summary(out, ercot) -> pd.DataFrame:
    """One row per solved_<date>.csv in out: model lam vs ERCOT hourly hub average min/median/max, hours with relief > 0 and lam < 0."""
    rows = []
    for f in sorted(out.glob("solved_????-??-??.csv")):
        d, e = pd.read_csv(f), ercot[f.stem[-10:]]
        rows.append({"date": f.stem[-10:], "lam_min": d.lam.min(), "lam_med": d.lam.median(), "lam_max": d.lam.max(),
                     "ercot_min": e.min(), "ercot_med": e.median(), "ercot_max": e.max(),
                     "hours_relief_gt0": int((d.relief_mw > 1e-3).sum()), "hours_lam_lt_0": int((d.lam < -1e-6).sum()),
                     "must_run_gw": pd.read_csv(f.with_name(f.name.replace("solved", "supply"))).must_run_mw.median() / 1e3})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("--dates", nargs="*", default=[])
    p.add_argument("--solve", nargs="*", default=[])
    a = p.parse_args()
    case = get_case(a.case)
    out = case.results_dir / "price_check"
    out.mkdir(parents=True, exist_ok=True)
    days_dir = case.results_dir / "battery_days"
    lam_vs_ercot(days_dir, ercot_hourly()).round(1).to_csv(out / "lam_vs_ercot.csv", index=False)
    case = base_only_case(case, out, 0.0)
    days = pick_days(case)
    for date in dict.fromkeys(a.dates + a.solve):
        md, keys, quad = series25_day_model(case, days[date])
        sup = supply_table(case, days[date], md, keys)
        sup.round(3).to_csv(out / f"supply_{date}.csv", index=False)
        if date in a.solve:
            solved_table(case, md, keys, quad, sup).round(3).to_csv(out / f"solved_{date}.csv", index=False)
        print(f"{date} written", flush=True)
    price_summary(out, ercot_hourly()).round(1).to_csv(out / "price_summary.csv", index=False)


if __name__ == "__main__":
    main()
