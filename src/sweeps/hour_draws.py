"""Solve a chosen set of hours at the same N law draws, for ground truth on the annual average.

Case-neutral entry point.  The hours come from data/<case>/draw_hours.json (written by
`sweeps.select_draw_hours`); the N build outcomes are one seeded draw of a stored law, common to
all hours, so A_c(x) = mean over hours of mu_c(x, h) is defined per draw.  Solves use the same
N-1 SCDCOPF and check-union-augment loop as `hour_screen`, on a screened contingency set private
to this run: seeded from data/<case>/draw_contingencies.json (the case's own screened.json is
left alone), grown under <out>/ as solves find violated contingencies.

Hours are solved in groups of `workers // workers_per_hour` at once (workers_per_hour workers per
hour, splitting that hour's draws); each group walks the draws in chunks of CHUNK, one resumable
part pair per (group, chunk), named part_{group*1000 + chunk}.

Output (<out>):
    mu_cache/part_XXXXXXXX.parquet     hour, draw, constraint, mu (signed, per MW; binding only)
    solve_cache/part_XXXXXXXX.parquet  hour, draw, lam, load_shed_mw
    timing_cache/part_XXXXXXXX.parquet hour, draw, setup_s, solve_s, check_s (wall seconds of the
                                       worker's model build for that hour, the solve, and the
                                       dropped-contingency check; last round of each chunk only)
    run_summary.json                   one record per invocation (start/end, wall seconds, cores,
                                       SLURM node, solves, contingencies added) plus totals
    draws.npy                          (N, ngen) int8 build outcomes, row = draw id
    meta.json                          law, seed, N, hours

Usage:
    uv run python -m src.sweeps.hour_draws --case activsg2000_v12_lev20g --n-draws 20000 \
        --workers 40 --out results/activsg2000_v12_lev20g/hour_draws
"""

import argparse
import dataclasses
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.cases import registry
from src.model import evaluator
from src.sampling.law_store import load_law
from src.sampling.structured_sampling import sample_structured
from src.sweeps.enumerate_configs import CHUNK
from src.sweeps.hour_screen import chunk_rows, load_hours, solve_hours

SEED = 20250101


def draw_outcomes(case, law, n, seed):
    """(n, ngen) int8 iid draws of the stored law, seeded."""
    mrf = load_law(case, law)
    return sample_structured(mrf.h, mrf.J, case.candidate_groups() or [], n,
                             np.random.default_rng(seed)).astype(np.int8)


def private_case(case, out, names):
    """Copy of `case` whose screened set is `names` (kept in <out>), reused if already there."""
    screened, record = out / "screened.json", out / "contingencies.json"
    if not screened.exists():
        data = json.loads(case.case_file.read_text())
        data["elements"]["contingency"] = {k: data["elements"]["contingency"][k] for k in names}
        screened.write_text(json.dumps(data))
        record.write_text(json.dumps({"n_kept": len(names), "contingencies": {
            n: {"n_configs_bound": 0, "max_mu": 0.0, "found_in_sweep_chunk": "seed"}
            for n in names}}, indent=1))
    return dataclasses.replace(case, paths={**case.paths, "screened": screened,
                                            "contingencies": record})


def hour_groups(snaps, size):
    """Consecutive lists of at most `size` snapshot records."""
    return [snaps[i:i + size] for i in range(0, len(snaps), size)]


def timing_rows(ids, group, per_snapshot):
    """(hour, draw, setup_s, solve_s, check_s) rows; per_snapshot[i] has one result per hour."""
    return [(r.snapshot, d, *r.timing) for d, snaps in zip(ids, per_snapshot) for r in snaps]


def write_timing(out, part, rows):
    """Write one chunk's timing rows."""
    pd.DataFrame(rows, columns=["hour", "draw", "setup_s", "solve_s", "check_s"]).astype(
        {"draw": "int32"}).to_parquet(out / "timing_cache" / part)


def hours_from_file(path):
    """Hour timestamps from a JSON {"hours": [...]} or a CSV with an `hour` column."""
    if path.suffix == ".csv":
        return pd.read_csv(path)["hour"].tolist()
    return json.loads(path.read_text())["hours"]


def seed_names(case):
    """Starting contingency names: draw_contingencies.json if present, else the case's own record."""
    f = case.data_dir / "draw_contingencies.json"
    if f.exists():
        return json.loads(f.read_text())["names"]
    return list(json.loads(case.contingency_file.read_text())["contingencies"])


def record_run(out, start, end, workers, solves, added):
    """Append this invocation to run_summary.json and refresh the totals."""
    f = out / "run_summary.json"
    prev = json.loads(f.read_text()) if f.exists() else {"invocations": []}
    env = {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_CPUS_ON_NODE",
                                          "SLURM_JOB_PARTITION", "SLURM_JOB_CPUS_PER_NODE")}
    prev["invocations"].append({"start": datetime.fromtimestamp(start).isoformat(timespec="seconds"),
                                "end": datetime.fromtimestamp(end).isoformat(timespec="seconds"),
                                "wall_s": end - start, "workers": workers, "solves": solves,
                                "contingencies_added": added, "node_cpus": os.cpu_count(), **env})
    inv = prev["invocations"]
    prev.update(total_wall_s=sum(i["wall_s"] for i in inv), total_solves=sum(i["solves"] for i in inv),
                total_core_s=sum(i["wall_s"] * i["workers"] for i in inv))
    f.write_text(json.dumps(prev, indent=1))


def write_part(out, part, mu_rows, solve_rows):
    """Write the signed-dual and solve rows of one chunk as a part pair."""
    pd.DataFrame(mu_rows, columns=["hour", "draw", "constraint", "mu"]).astype(
        {"mu": "float32", "draw": "int32"}).to_parquet(out / "mu_cache" / part)
    pd.DataFrame(solve_rows, columns=["hour", "draw", "lam", "load_shed_mw"]).astype(
        {"draw": "int32"}).to_parquet(out / "solve_cache" / part)


def run(case, snaps, bits, out, workers, workers_per_hour, chunk):
    """Solve every (hour group, draw chunk) not already written; one progress line per chunk."""
    groups = hour_groups(snaps, max(1, workers // workers_per_hour))
    todos = [[s for s in range(0, len(bits), chunk)
              if not (out / "mu_cache" / f"part_{g * 1000 + s // chunk:08d}.parquet").exists()]
             for g in range(len(groups))]
    total = sum(sum(min(chunk, len(bits) - s) for s in t) * len(gr) for t, gr in zip(todos, groups))
    t0, solved, added_all = time.time(), 0, []
    for g, (group, todo) in enumerate(zip(groups, todos)):
        if not todo:
            continue
        with evaluator.SnapshotParallel(case, case.relief_buses(), True, 1, workers_per_hour,
                                        snapshots=group) as target:
            for s in todo:
                part = f"part_{g * 1000 + s // chunk:08d}.parquet"
                ids = np.arange(s, min(s + chunk, len(bits)))
                per_snapshot, added = solve_hours(case, target, bits[ids], f"g{g}:{s}")
                added_all += added
                write_timing(out, part, timing_rows(ids.tolist(), group, per_snapshot))
                write_part(out, part, *chunk_rows(ids.tolist(), group, per_snapshot))
                solved += len(ids) * len(group)
                rate = (time.time() - t0) / solved
                print(f"  group {g + 1}/{len(groups)} draws {s + len(ids)}/{len(bits)}  "
                      f"{solved}/{total} solves this run  {1000 * rate:.1f} wall ms/solve  "
                      f"elapsed {(time.time() - t0) / 60:.1f} min  "
                      f"eta {rate * (total - solved) / 60:.1f} min", flush=True)
    return t0, solved, sorted(set(added_all))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--law", default="bernoulli")
    ap.add_argument("--n-draws", type=int, default=20000)
    ap.add_argument("--draw-pool", type=int, default=None,
                    help="draw this many, use the first n-draws (matches a larger job's draws)")
    ap.add_argument("--hours-file", default="draw_hours.json", help="under data/<case>/")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-hours", type=int, default=None, help="only the first k listed hours")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--workers-per-hour", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    case = registry.get(a.case)
    out = Path(a.out)
    for d in ("mu_cache", "solve_cache", "timing_cache"):
        (out / d).mkdir(parents=True, exist_ok=True)
    hours = hours_from_file(case.data_dir / a.hours_file)[:a.n_hours]
    names = seed_names(case)
    snaps = load_hours(sorted({h[5:7] for h in hours}), hours=hours)
    bits = draw_outcomes(case, a.law, a.draw_pool or a.n_draws, a.seed)[:a.n_draws]
    np.save(out / "draws.npy", bits)
    (out / "meta.json").write_text(json.dumps({"case": case.name, "law": a.law, "seed": a.seed,
                                               "n_draws": a.n_draws, "hours": hours}))
    workers = a.workers or evaluator.available_cores()
    print(f"{case.name}: {len(snaps)} hours x {len(bits)} draws of {a.law} (seed {a.seed}), "
          f"{workers} workers, {len(names)} seed contingencies -> {out}", flush=True)
    t0, solved, added = run(private_case(case, out, names), snaps, bits, out, workers,
                            a.workers_per_hour, a.chunk)
    record_run(out, t0, time.time(), workers, solved, added)


if __name__ == "__main__":
    main()
