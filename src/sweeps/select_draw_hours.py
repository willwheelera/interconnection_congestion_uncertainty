"""Choose the hours and the starting contingency list for the hour-draws job (`sweeps.hour_draws`).

Reads the full-year hour screen (hour, config, constraint, mu).  Writes, under data/<case>/:

    draw_hours.json            {"rule", "seed", "hours": [...]}: 35 congested + 15 random hours
    draw_contingencies.json    {"rule", "names": [...]}: kept set (screened.json) plus the
        augmentations the screen found, except those found in chunks that held a bad hour

Rule: score(hour) = mean over screen configs of sum over constraints of |mu|.  Bad hours are
dropped.  Congested: top `PER_MONTH` hours of each month, at most one per calendar day,
then the best `N_TOP` of those.  Random: `N_RANDOM` hours from the rest, seeded.

With --day-runs, instead writes draw_hour_runs.json: the N_DAYS days with the highest daily sum
of the same score (one per month, no bad or incomplete days), all 24 hours each.

Usage:
    uv run python -m src.sweeps.select_draw_hours --case activsg2000_v12_lev20g
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.cases import registry
from src.sweeps.hour_screen import load_hours

N_TOP, N_RANDOM, PER_MONTH, SEED = 35, 15, 3, 0
BAD_HOURS = [("2025-04-17", 0, 6), ("2025-12-18", 1, 6)]   # (date, first hour, last hour)
N_DAYS = 5               # consecutive-hour runs (one calendar day each)
SCREEN_WORKERS = 40       # hours per chunk of the full-year screen (chunk = part file)


def bad_mask(hours):
    """Boolean (n,) true for timestamps (strings or Timestamps, n) inside a BAD_HOURS window."""
    ts = pd.to_datetime(pd.Series(hours))
    bad = np.zeros(len(ts), dtype=bool)
    for date, h0, h1 in BAD_HOURS:
        bad |= ((ts.dt.strftime("%Y-%m-%d") == date) & ts.dt.hour.between(h0, h1)).to_numpy()
    return bad


def hour_scores(mu):
    """Series hour -> mean over configs of sum over constraints of |mu|, from the screen frame."""
    per_cfg = mu.assign(a=mu["mu"].abs()).groupby(["hour", "config"])["a"].sum()
    return per_cfg.groupby("hour").mean()


def pick_hours(score, n_top=N_TOP, n_random=N_RANDOM, per_month=PER_MONTH, seed=SEED):
    """(congested, random) hour lists from a score Series indexed by timestamp string, bad hours removed."""
    score = score[~bad_mask(score.index)]
    ts = pd.to_datetime(score.index)
    df = pd.DataFrame({"score": score.to_numpy(), "month": ts.month, "day": ts.strftime("%Y-%m-%d")},
                      index=score.index).sort_values("score", ascending=False)
    top = df.drop_duplicates(["month", "day"]).groupby("month").head(per_month)
    congested = list(top.sort_values("score", ascending=False).index[:n_top])
    rest = np.array(sorted(set(score.index) - set(congested)))
    rng = np.random.default_rng(seed)
    return congested, sorted(rng.choice(rest, n_random, replace=False).tolist())


def pick_day_runs(score, n_days=N_DAYS):
    """(hours, days): the `n_days` calendar days with the highest summed score, at most one per month.

    score: Series indexed by timestamp string.  Days with a bad-hour window or fewer than 24
    hours are excluded; hours is the sorted list of all 24 timestamps of each chosen day.
    """
    ts = pd.to_datetime(score.index)
    day = pd.Series(ts.strftime("%Y-%m-%d"), index=score.index)
    bad_days = set(day[bad_mask(score.index)])
    df = pd.DataFrame({"score": score.to_numpy(), "day": day.to_numpy()}, index=score.index)
    daily = df.groupby("day")["score"].agg(["sum", "size"])
    daily = daily[(daily["size"] == 24) & ~daily.index.isin(bad_days)]
    daily = daily.assign(month=daily.index.str[5:7]).sort_values("sum", ascending=False)
    days = sorted(daily.drop_duplicates("month").index[:n_days])
    return sorted(score.index[day.isin(days).to_numpy()]), days


def write_day_runs(case, score):
    """Write data/<case>/draw_hour_runs.json from the score Series."""
    hours, days = pick_day_runs(score)
    rule = (f"daily sum of the hour score (mean over screen configs of sum_c |mu|); days with a bad "
            f"window {BAD_HOURS} or fewer than 24 screened hours excluded; best {N_DAYS} days, "
            f"at most one per month; all 24 hours (00:00-23:00 US/Central) of each")
    (case.data_dir / "draw_hour_runs.json").write_text(json.dumps(
        {"rule": rule, "days": days, "hours": hours}, indent=1))
    print(f"{len(days)} days {days}; {len(hours)} hours")


def bad_chunks(months, workers=SCREEN_WORKERS):
    """Screen chunk ids (start index of each `workers`-hour part) that contain a bad hour."""
    snaps = load_hours(months)
    stamps = [s["timestamp"] for s in snaps]
    idx = np.flatnonzero(bad_mask(stamps))
    return {int(workers * (i // workers)) for i in idx}


def seed_contingencies(case, augmented, drop_chunks):
    """Kept-set names plus augmentation names whose screen chunk is not in drop_chunks."""
    record = json.loads(case.contingency_file.read_text())
    names = list(record["contingencies"])
    names += [n for n, c in augmented.items() if c not in drop_chunks and n not in names]
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--screen", default="hour_screen_2025_full", help="folder under results/<case>/")
    ap.add_argument("--day-runs", action="store_true", help="write draw_hour_runs.json only")
    a = ap.parse_args()
    case = registry.get(a.case)
    screen = case.results_dir / a.screen
    mu = pd.read_parquet(screen / "mu_cache.parquet")
    if a.day_runs:
        return write_day_runs(case, hour_scores(mu))
    congested, rand = pick_hours(hour_scores(mu))
    rule = (f"score = mean over screen configs of sum_c |mu|; bad hours {BAD_HOURS} dropped; "
            f"top {PER_MONTH} hours per month (<= 1 per day), best {N_TOP} of them; "
            f"plus {N_RANDOM} random from the rest")
    out = {"rule": rule, "seed": SEED, "n_congested": len(congested), "congested": congested,
           "random": rand, "hours": sorted(congested + rand)}
    (case.data_dir / "draw_hours.json").write_text(json.dumps(out, indent=1))
    months = [f"{m:02d}" for m in range(1, 13)]
    drop = bad_chunks(months)
    aug = json.loads((screen / "augmented.json").read_text())
    names = seed_contingencies(case, aug, drop)
    (case.data_dir / "draw_contingencies.json").write_text(json.dumps({
        "rule": f"kept set + screen augmentations except chunks {sorted(drop)} (bad hours)",
        "names": names}, indent=1))
    print(f"{len(out['hours'])} hours; {len(names)} contingencies "
          f"({len(aug)} augmented in screen, chunks dropped {sorted(drop)})")


if __name__ == "__main__":
    main()
