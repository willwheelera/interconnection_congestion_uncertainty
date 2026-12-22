"""Hour sampling with scores from a subset of builds, error evaluated on in-sample or held-out builds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.sweeps.hour_sampling_check import capped_probs, dense_mu

SEED = 20250101
SIZES = (100, 200, 300, 400, 500, 1000)
SHARES = (0.0, 0.1, 0.25, 0.5)
SCORE_BUILDS = ("none", "all", "draw:bernoulli:1", "draw:mrf_cobuild_r010:1")


def hour_scores(mu_s):
    """mu_s (H,Ks,C) -> (H,) score: RMS over builds of the norm of mu scaled by each constraint's RMS."""
    S = np.sqrt((mu_s.astype(np.float64) ** 2).mean((0, 1)))
    z2 = (mu_s / np.where(S > 0, S, 1.0)) ** 2
    return np.sqrt(z2.sum(2).mean(1)), S


def mixed_probs(score, n, share):
    """Inclusion probs: (1-share)*n from score-proportional capped probs plus share*n uniform; sums to n."""
    H = len(score)
    pi = capped_probs(score, int(round(n * (1 - share))), 0.01) if share < 1 else np.zeros(H)
    return np.minimum(pi + share * n / H, 1.0)


def rel_abs_stats(est, A, thresh=100.0):
    """est (R,C), A (C,) -> RMS errors; relative for |A|>=thresh, absolute for the rest."""
    rms = np.sqrt(((est - A) ** 2).mean(0))
    big = np.abs(A) >= thresh
    return rms, big


def evaluate(mu, eval_idx, pi, R, rng, ratio_pi=None):
    """HT estimates for each eval build; returns list of RMS error arrays (C,)."""
    H = mu.shape[0]
    take = rng.random((R, H)) < pi
    w = (take / pi).astype(np.float32)
    return [np.sqrt((((w @ mu[:, k, :]) / H - mu[:, k, :].mean(0)) ** 2).mean(0)) for k in eval_idx]


def uniform_eval(mu, eval_idx, n, R, rng):
    return evaluate(mu, eval_idx, np.full(mu.shape[0], n / mu.shape[0]), R, rng)


def summarize_row(rms_list, A_list, thresh=100.0):
    """Worst/p90 relative error over |A|>=thresh (per build, then worst over builds), worst absolute for rest."""
    w, p, a = [], [], []
    for rms, A in zip(rms_list, A_list):
        big = np.abs(A) >= thresh
        rel = rms[big] / np.abs(A[big])
        w.append(rel.max())
        p.append(np.percentile(rel, 90))
        a.append(rms[~big].max())
    return max(w), max(p), max(a)


def missed_constraints(mu, score_idx, eval_idx, thresh=100.0, near=10.0):
    """Constraints with |A|>=thresh in some eval build and RMS over hours < near $ in the scoring builds."""
    S = np.sqrt((mu[:, score_idx, :].astype(np.float64) ** 2).mean((0, 1)))
    A = np.abs(mu[:, eval_idx, :].mean(0)).max(0)
    return (A >= thresh) & (S < near)


def run(mu, score_idx, eval_idx, sizes, shares, R, seed, missed=None):
    rng = np.random.default_rng(seed)
    score, _ = hour_scores(mu[:, score_idx, :])
    A_list = [mu[:, k, :].mean(0) for k in eval_idx]
    rows = []
    for n in sizes:
        designs = [("uniform", uniform_eval(mu, eval_idx, n, R, rng))]
        for u in shares:
            designs.append((f"IS u={u:g}", evaluate(mu, eval_idx, mixed_probs(score, n, u), R, rng)))
        for name, rms in designs:
            w, p, a = summarize_row(rms, A_list)
            row = dict(n=n, design=name, worst_rel=w, p90_rel=p, worst_abs_small=a)
            if missed is not None and missed.any():
                rel = [r[missed] / np.maximum(np.abs(A[missed]), 100.0) for r, A in zip(rms, A_list)]
                row["missed_worst_rel"] = max(x.max() for x in rel)
            rows.append(row)
    return pd.DataFrame(rows)


def concentration(mu):
    """Share of annual sum |mu| in top 1% and 5% of hours, per build."""
    tot = np.abs(mu).sum(2)
    out = []
    for k in range(mu.shape[1]):
        t = np.sort(tot[:, k])[::-1]
        c = np.cumsum(t) / t.sum()
        H = len(t)
        out.append((c[int(0.01 * H) - 1], c[int(0.05 * H) - 1]))
    return np.array(out)


def load(d):
    sol = pd.read_parquet(d / "solve_cache.parquet", columns=["hour", "config"])
    hours = np.sort(sol["hour"].unique())
    configs = list(sol["config"].unique())
    mu, cons = dense_mu(pd.read_parquet(d / "mu_cache.parquet"), hours, configs)
    return mu, cons, configs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/activsg2000_v12_levfull/hour_screen_2025_full")
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--score-builds", nargs="+", default=list(SCORE_BUILDS))
    a = ap.parse_args()
    d = Path(a.dir)
    mu, cons, configs = load(d)
    sc = [configs.index(c) for c in a.score_builds]
    ev = [k for k in range(len(configs)) if k not in sc]
    big = [(np.abs(mu[:, k, :].mean(0)) >= 100).sum() for k in range(len(configs))]
    print("builds", configs, "constraints with |A|>=100:", big)
    print("top1%, top5% share per build:", np.round(concentration(mu), 3).tolist())
    ins = run(mu, list(range(len(configs))), list(range(len(configs))), SIZES, SHARES, a.reps, SEED)
    miss = missed_constraints(mu, sc, ev)
    print("missed-spike constraints:", miss.sum(), list(cons[miss]))
    hold = run(mu, sc, ev, SIZES, SHARES, a.reps, SEED, miss)
    out = d / "analysis"
    out.mkdir(exist_ok=True)
    ins.to_csv(out / "hour_sampling_insample.csv", index=False)
    hold.to_csv(out / "hour_sampling_holdout.csv", index=False)
    print("IN-SAMPLE (scores from all builds, evaluated on all builds)")
    print(ins.round(3).to_string(index=False))
    print("HELD-OUT (scores from", a.score_builds, ")")
    print(hold.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
