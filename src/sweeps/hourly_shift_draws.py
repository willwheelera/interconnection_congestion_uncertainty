"""Shift-model test on the hour-draws ground truth: how many solves per hour are needed as hours grow.

Reads the merged output of `sweeps.hour_draws` (results/<case>/hour_draws/mu_cache.parquet),
Y[h, c, d] = signed mu of constraint c at hour h under draw d (0 where nothing binds).  For H
hours (random subsets of the solved hours, new subset per seed; H = all uses every hour), the
shift model mu ~ f(a_h + w.x) of `hourly_shift_check` is fitted on m draws per hour and scored
against A_c(x) = mean over the H hours of mu_c(x, h) on all draws (equal weights): ratio =
RMS(A - prediction) / sd(A).  Median over seeds.

    uv run python -m src.sweeps.hourly_shift_draws --case activsg2000_v12_lev20g
Writes results/<case>/hour_draws/shift_vs_hours.csv.
"""

import argparse
import json

import numpy as np
import pandas as pd

from src.cases.registry import get_case
from src.sweeps.cache_files import cache_files
from src.sweeps.hourly_shift_check import shift_ratio
from src.sweeps.screen_predictor_check import SD_MIN

HS = (8, 20, 50)
MS = (2, 5, 10, 25)
SEEDS = range(5)
TOP = 25


def load_Y(folder, top=TOP):
    """(Y (H, C, N) float32, hours, constraints, bits (N, P) float) for the `top` constraints by sum |mu|."""
    meta = json.loads((folder / "meta.json").read_text())
    bits = np.load(folder / "draws.npy").astype(float)
    mu = pd.read_parquet(cache_files(folder / "mu_cache")[0])
    cons = mu.assign(a=mu["mu"].abs()).groupby("constraint")["a"].sum().nlargest(top).index.tolist()
    mu = mu[mu["constraint"].isin(cons)]
    hi = pd.Index(meta["hours"]).get_indexer(mu["hour"])
    ci = pd.Index(cons).get_indexer(mu["constraint"])
    Y = np.zeros((len(meta["hours"]), len(cons), len(bits)), dtype=np.float32)
    Y[hi, ci, mu["draw"].to_numpy()] = mu["mu"].to_numpy()
    return Y, meta["hours"], cons, bits


def subset_hours(n_hours, H, seed):
    """H distinct hour indices out of n_hours, seeded (all hours, in order, when H >= n_hours)."""
    if H >= n_hours:
        return np.arange(n_hours)
    return np.sort(np.random.default_rng(seed).choice(n_hours, H, replace=False))


def run(Y, cons, bits, Hs=HS, ms=MS, seeds=SEEDS):
    """DataFrame (constraint, H, m, ratio, sd_A): median over seeds of the shift-model ratio."""
    w = np.full(bits.shape[0], 1.0 / bits.shape[0])
    rows = []
    for c, name in enumerate(cons):
        for H in Hs:
            for m in ms:
                r = []
                for s in seeds:
                    Yc = Y[subset_hours(Y.shape[0], H, 100 + s), c].astype(float)
                    A = Yc.mean(0)
                    sd_A = float(A.std())
                    if sd_A > SD_MIN:
                        r.append(shift_ratio(Yc, bits, w, A, sd_A, m, s))
                if r:
                    rows.append({"constraint": name, "H": min(H, Y.shape[0]), "m": m,
                                 "ratio": float(np.median(r)), "sd_A": sd_A})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--folder", default="hour_draws")
    ap.add_argument("--top", type=int, default=TOP)
    a = ap.parse_args()
    folder = get_case(a.case).results_dir / a.folder
    Y, hours, cons, bits = load_Y(folder, a.top)
    df = run(Y, cons, bits)
    df.to_csv(folder / "shift_vs_hours.csv", index=False)
    print(df.pivot_table(index=["H", "m"], values="ratio", aggfunc="median").round(3).to_string())


if __name__ == "__main__":
    main()
