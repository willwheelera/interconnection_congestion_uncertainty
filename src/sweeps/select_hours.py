"""Choose hours by importance sampling from a full-year hour screen.

Scores come from every build in the screen (`hour_sampling_holdout.hour_scores`); inclusion
probabilities are `mixed_probs` (score-proportional plus a uniform share, capped at 1).  Hours are
drawn independently with those probabilities (Poisson sampling, as in the holdout evaluation), so
the count is random with mean n.  Horvitz-Thompson weights are 1/pi.

Output CSV columns: hour, pi, weight (1/pi), score.

Usage:
    uv run python -m src.sweeps.select_hours --screen results/<case>/hour_screen_2025_full \
        --n 300 --uniform-share 0.1 --seed 20260101 --out data/<case>/main_run_hours.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.sweeps.analyze_hour_screen import exclusion_mask
from src.sweeps.hour_screen import load_hours
from src.sweeps.hour_sampling_check import dense_mu
from src.sweeps.hour_sampling_holdout import hour_scores, mixed_probs

EXCLUDE = ["2025-12-18 01:00,2025-12-18 06:00", "2025-04-17 00:00,2025-04-17 05:00"]


def choose(hours, score, n, share, seed):
    """hours (H,) labels, score (H,) -> DataFrame (hour, pi, weight, score) of the sampled hours."""
    pi = mixed_probs(score, n, share)
    take = np.random.default_rng(seed).random(len(hours)) < pi
    return pd.DataFrame({"hour": np.asarray(hours)[take], "pi": pi[take],
                         "weight": 1.0 / pi[take], "score": score[take]})


def check_complete(sol, expected_hours, labels):
    """Raise unless sol (columns hour, config) has every expected hour for every config label."""
    have = set(zip(pd.to_datetime(sol["hour"]), sol["config"]))
    missing = [(h, c) for h in pd.to_datetime(expected_hours) for c in labels if (h, c) not in have]
    if missing:
        raise SystemExit(f"incomplete screen: {len(missing)} of {len(expected_hours) * len(labels)} "
                         f"(hour, config) solves missing, first {missing[0]}")


def screen_scores(d, exclude, months=None):
    """(hours, score) from the screen folder, bad-data ranges dropped before scoring."""
    sol = pd.read_parquet(d / "solve_cache.parquet", columns=["hour", "config"])
    if months is not None:
        expected = [x["timestamp"] for x in load_hours(months)]
        check_complete(sol, expected, json.loads((d / "configs.json").read_text()))
    hours = np.sort(sol["hour"].unique())
    hours = hours[~exclusion_mask(hours, exclude)]
    configs = list(sol["config"].unique())
    mu_df = pd.read_parquet(d / "mu_cache.parquet")
    mu, _ = dense_mu(mu_df[mu_df["hour"].isin(hours)], hours, configs)
    return hours, hour_scores(mu)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", help="accepted for the slurm template; unused")
    ap.add_argument("--screen", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--uniform-share", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--months", nargs="+", default=[f"{m:02d}" for m in range(1, 13)],
                    help="months the screen was given; every hour x config must be present")
    ap.add_argument("--exclude", nargs="*", default=EXCLUDE)
    a = ap.parse_args()
    hours, score = screen_scores(Path(a.screen), a.exclude, a.months)
    out = choose(hours, score, a.n, a.uniform_share, a.seed)
    out.to_csv(a.out, index=False)
    pi = mixed_probs(score, a.n, a.uniform_share)
    print(f"{len(hours)} screened hours after exclusion; chose {len(out)} (expected {a.n}, "
          f"sd {np.sqrt((pi * (1 - pi)).sum()):.1f}); certain (pi=1): {(pi >= 1).sum()}; "
          f"min pi {pi.min():.4f}; sum of weights {out['weight'].sum():.0f} (target {len(hours)})")


if __name__ == "__main__":
    main()
