"""Full-day battery LPs of texas2k_series25: its 66 in-service MWH units as 2 h batteries, base-case limits, no queue.

Days: the Wednesday of each month falling on days 14-20 of 2025.  Writes to <results>/battery_days/:
<date>_bat.parquet (hour, battery, bus, zone, v, charge_mw, discharge_mw, soc, lmp), <date>_mu.parquet (hour, constraint, mu),
<date>_lam.parquet (hour, lam), days.csv (date, lp_s, rss_gb, obj).

Usage:  uv run python -m src.sweeps.series25_battery_days --case texas2k_series25 [--n-days 1]
"""
import argparse
import json
import resource
import time

import numpy as np
import pandas as pd

from src.cases.registry import get_case
from src.cases.texas.series25_batteries import battery_keys
from src.sweeps.battery_day import make_dispatch_like, solve_day_lp, storage_element, take_polynomial_costs
from src.sweeps.first_look_hours import base_only_case
from src.sweeps.uc_timing_check import uc_model_data
from src.sweeps.uc_vs_dispatch import add_relief_to_uc


def pick_days(case, per_month: int | None = None) -> dict[str, list[dict]]:
    """{date: 24 hourly snapshots}: the Wednesday falling on days 14-20 of each month, or (per_month) the first per_month Wednesdays."""
    days = {}
    for f in sorted(case.hour_snapshot_dir.glob("2025_??.json")):
        snaps = json.loads(f.read_text())["snapshots"]
        for s in snaps:
            t = pd.Timestamp(s["timestamp"])
            if t.weekday() == 2 and (14 <= t.day <= 20 if per_month is None else t.day <= 7 * per_month):
                days.setdefault(str(t.date()), []).append(s)
    return days


def series25_day_model(case, snaps):
    """(md, battery keys, quad): day model with the MWH generators replaced by storage elements."""
    md = uc_model_data(case, snaps, [])
    gens = md.data["elements"]["generator"]
    keys = battery_keys(gens)
    stor = md.data["elements"].setdefault("storage", {})
    for k in keys:
        g = gens.pop(k)
        stor[f"bat_{k}"] = storage_element(g["bus"], float(g["p_max"]))
    for g in gens.values():
        if g["p_cost"]["cost_curve_type"] == "polynomial":
            assert g["p_cost"]["values"].pop("3", 0.0) == 0.0
    add_relief_to_uc(md, case)
    make_dispatch_like(md)
    return md, keys, take_polynomial_costs(md)


def day_tables(md, keys, res):
    """(bat DataFrame, mu DataFrame, lam DataFrame) of a solved day."""
    T, nb = res["v"].shape
    bus_idx = {b: i for i, b in enumerate(res["buses"])}
    els = md.data["elements"]
    bus = np.array([els["storage"][f"bat_{k}"]["bus"] for k in keys])
    lmp = res["lmp"][:, [bus_idx[b] for b in bus]]
    h = np.repeat(np.arange(T), nb)
    bat = pd.DataFrame({"hour": h, "battery": np.tile(keys, T), "bus": np.tile(bus, T),
                        "zone": np.tile([els["bus"][b]["zone"] for b in bus], T),
                        "v": res["v"].ravel(), "charge_mw": res["charge_mw"].ravel(),
                        "discharge_mw": res["discharge_mw"].ravel(), "soc": res["soc"].ravel(),
                        "lmp": lmp.ravel()})
    mu = pd.DataFrame(res["rows"], columns=["hour", "constraint", "mu"])
    return bat, mu, pd.DataFrame({"hour": np.arange(T), "lam": res["lam"]})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("--n-days", type=int, default=None)
    p.add_argument("--per-month", type=int, default=None)
    p.add_argument("--out", default="battery_days")
    p.add_argument("--part", type=int, nargs=2, default=(0, 1), help="i n: solve days i, i+n, ... (parallel workers)")
    a = p.parse_args()
    case = get_case(a.case)
    out = case.results_dir / a.out
    out.mkdir(parents=True, exist_ok=True)
    case = base_only_case(case, out, 0.0)
    rows = []
    days = list(pick_days(case, a.per_month).items())[:a.n_days][a.part[0]::a.part[1]]
    t_start = time.time()
    for k, (date, snaps) in enumerate(days):
        t0 = time.time()
        md, keys, quad = series25_day_model(case, snaps)
        res = solve_day_lp(md, keys, quad)
        for name, df in zip(("bat", "mu", "lam"), day_tables(md, keys, res)):
            df.to_parquet(out / f"{date}_{name}.parquet")
        rows.append({"date": date, "total_s": time.time() - t0, "lp_s": res["lp_s"], "obj": res["obj"],
                     "status": res["lp_status"], "rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6})
        el = time.time() - t_start
        print(f"{date} day {k + 1}/{len(days)} elapsed {el:.0f}s ETA {el / (k + 1) * (len(days) - k - 1):.0f}s {rows[-1]}", flush=True)
        pd.DataFrame(rows).to_csv(out / f"days_part{a.part[0]}.csv", index=False)


if __name__ == "__main__":
    main()
