"""Pick screening hours in four disjoint strata from the hourly snapshots.

Strata, taken in this order: (a) highest total load, (b) highest wind+solar output,
(c) lowest net load (load - wind - solar), (d) uniform random draw from the remaining hours.
Total load is the `Total` column of data/hour_snapshots/<year>_<MM>_load.csv; wind and solar are
`wind_gen_systemwide` and `solar_gen_systemwide` of <year>_<MM>_renewable.csv.

Output CSV: hour, stratum, stratum_size, weight = stratum_size / n_in_stratum / total_hours.

Usage:
    uv run python -m src.sweeps.select_screen_hours --months 01 02 04 --out hours.csv --seed 0
"""

import argparse

import numpy as np
import pandas as pd

from src.sweeps.hour_screen import HOUR_DIR

N_PER_STRATUM = 50


def load_series(months, year=2025):
    """DataFrame indexed by hour timestamp with columns load, renewable, net (MW)."""
    parts = []
    for m in months:
        ld = pd.read_csv(HOUR_DIR / f"{year}_{m}_load.csv", parse_dates=["timestamp"])
        rn = pd.read_csv(HOUR_DIR / f"{year}_{m}_renewable.csv", parse_dates=["timestamp"])
        df = ld.set_index("timestamp")[["Total"]].rename(columns={"Total": "load"}).join(
            rn.set_index("timestamp")[["wind_gen_systemwide", "solar_gen_systemwide"]],
            how="inner").dropna()
        df["renewable"] = df.pop("wind_gen_systemwide") + df.pop("solar_gen_systemwide")
        parts.append(df)
    df = pd.concat(parts).sort_index()
    df["net"] = df["load"] - df["renewable"]
    return df


def select_hours(df, rng, n=N_PER_STRATUM):
    """Disjoint hours per stratum (a load, b renewable, c net, d random); returns the CSV frame."""
    total, pool, rows = len(df), df, []
    for name, col, asc in (("a_load", "load", False), ("b_renewable", "renewable", False),
                           ("c_net", "net", True)):
        pick = pool.sort_values(col, ascending=asc).index[:n]
        rows.append((name, pick, n))
        pool = pool.drop(pick)
    pick = pool.index[np.sort(rng.choice(len(pool), n, replace=False))]
    rows.append(("d_random", pick, len(pool)))
    out = pd.concat([pd.DataFrame({"hour": p, "stratum": s, "stratum_size": size})
                     for s, p, size in rows], ignore_index=True)
    out["weight"] = out["stratum_size"] / n / total
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--months", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = select_hours(load_series(a.months), np.random.default_rng(a.seed))
    out.to_csv(a.out, index=False)
    print(f"{len(out)} hours, seed {a.seed}, weights sum {out.weight.sum():.4f} -> {a.out}")


if __name__ == "__main__":
    main()
