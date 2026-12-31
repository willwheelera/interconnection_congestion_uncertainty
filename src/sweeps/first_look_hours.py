"""Solve sample ERCOT-2025 hours on a case with base-case line limits only (no contingencies, no queue).

Writes <out>/mu_long.csv (hour, constraint, mu), <out>/hours.csv (per-hour status, time, peak RSS).
Hours: hour endings 4, 10, 16, 20 on the Wednesday of each month falling in days 14-20.

Usage:  uv run python -m src.sweeps.first_look_hours --case texas2k_series25 [--n-hours 1]
"""
import argparse
import dataclasses
import json
import resource
import time

import pandas as pd

from src.cases.registry import get_case
from src.model.relief import ALL_LOAD_BUSES
from src.model.scdcopf import build_persistent

HOUR_BEGIN = (3, 9, 15, 19)        # hour endings 4, 10, 16, 20


def pick_hours(case) -> list[tuple[str, dict]]:
    """[(timestamp, snapshot)] for HOUR_BEGIN on the mid-month Wednesday of each month."""
    picks = []
    for f in sorted(case.hour_snapshot_dir.glob("2025_??.json")):
        snaps = json.loads(f.read_text())["snapshots"]
        for s in snaps:
            t = pd.Timestamp(s["timestamp"])
            if t.weekday() == 2 and 14 <= t.day <= 20 and t.hour in HOUR_BEGIN:
                picks.append((s["timestamp"], s))
    return picks


def base_only_case(case, out_dir, renewable_offer):
    """The case with an empty contingency set, no screened file, and the given renewable offer."""
    md = json.loads(case.case_file.read_text())
    md["elements"]["contingency"] = {}
    path = out_dir / "base_only.json"
    path.write_text(json.dumps(md))
    recipe = dataclasses.replace(case.recipe, renewable_offer=renewable_offer)
    return dataclasses.replace(case, recipe=recipe, paths={**case.paths, "screened": path})


def solve_hour(case, snap) -> tuple[dict, dict]:
    """Build and solve one hour; returns (mu by constraint, meta)."""
    t0 = time.time()
    pm = build_persistent(case, snap, threads=4, relief_buses=ALL_LOAD_BUSES)
    mu = pm.solve([0] * len(pm.names))
    meta = {"time_s": time.time() - t0, "lam": pm.lam, "shed_mw": pm.load_shed(),
            "obj": pm.objective(), "rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
    return mu, meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("--n-hours", type=int, default=None)
    p.add_argument("--renewable-offer", type=float, default=0.0)
    a = p.parse_args()
    case = get_case(a.case)
    out = case.results_dir / "first_look"
    out.mkdir(parents=True, exist_ok=True)
    case = base_only_case(case, out, a.renewable_offer)
    rows, mus = [], []
    for ts, snap in pick_hours(case)[:a.n_hours]:
        try:
            mu, meta = solve_hour(case, snap)
            meta["status"] = "ok"
        except Exception as e:
            mu, meta = {}, {"status": f"{type(e).__name__}: {str(e)[:100]}"}
        rows.append({"timestamp": ts, **meta})
        mus += [{"timestamp": ts, "constraint": k, "mu": v} for k, v in mu.items()]
        print(ts, meta, f"binding={len(mu)}", flush=True)
        pd.DataFrame(rows).to_csv(out / "hours.csv", index=False)
        pd.DataFrame(mus, columns=["timestamp", "constraint", "mu"]).to_csv(out / "mu_long.csv", index=False)


if __name__ == "__main__":
    main()
