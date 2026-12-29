"""Screen many hours: which constraints bind, and how high is mu, at chosen build outcomes.

Case-neutral entry point for a snapshot-parallel case.  Instead of the case's own snapshots it
solves the hours in data/hour_snapshots/<year>_<MM>.json (built by
src/cases/texas/build_hour_snapshots.py), at each requested build outcome, with the same
N-1 SCDCOPF and the same check-union-augment loop as `enumerate_configs --screened`: a
contingency screening dropped that some hour violates is added to the case's screened set and
the chunk is redone.  Hours are solved in chunks, one worker (one built model) per hour.

Configs: `none` (nothing built), `all` (everything built), `draw:<law>:<seed>` (one draw of a
stored law, e.g. draw:bernoulli:1), `group:<k>` (only candidate group k, by index, built).

Output (<out>):
    mu_cache/part_XXXXXXXX.parquet     hour, config, constraint, mu (signed, per MW)
    solve_cache/part_XXXXXXXX.parquet  hour, config, lam, load_shed_mw
    configs.json                       {config label: 0/1 build vector}
    augmented.json                     contingencies the augmentation added, with chunk

Usage:
    uv run python -m src.sweeps.hour_screen --case activsg2000_v12_lev20g --months 04 07 \
        --configs none,all,draw:bernoulli:1 --out results/hour_screen/test
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.cases import registry
from src.cases.screen_contingencies import augment_screened
from src.model import evaluator
from src.paths import REPO_ROOT
from src.sampling.law_store import load_law
from src.sampling.structured_sampling import sample_structured

HOUR_DIR = REPO_ROOT / "data" / "hour_snapshots"
MAX_AUGMENT_ROUNDS = 10


def load_hours(months, year=2025, hours=None):
    """Snapshot records (list of dict) for the given months, optionally only the listed timestamps."""
    snaps = []
    for m in months:
        snaps += json.loads((HOUR_DIR / f"{year}_{m}.json").read_text())["snapshots"]
    if hours is not None:
        want = {pd.Timestamp(h) for h in hours}
        snaps = [s for s in snaps if pd.Timestamp(s["timestamp"]) in want]
    return snaps


def config_vectors(case, spec):
    """{label: int8 build vector (ngen,)} for a comma list of none, all, draw:<law>:<seed>."""
    out = {}
    for item in spec.split(","):
        if item == "none":
            out[item] = np.zeros(case.ngen, dtype=np.int8)
        elif item == "all":
            out[item] = np.ones(case.ngen, dtype=np.int8)
        elif item.startswith("group:"):
            v = np.zeros(case.ngen, dtype=np.int8)
            v[case.candidate_groups()[int(item.split(":")[1])]] = 1
            out[item] = v
        else:
            _, law, seed = item.split(":")
            mrf = load_law(case, law)
            out[item] = sample_structured(mrf.h, mrf.J, case.candidate_groups() or [], 1,
                                          np.random.default_rng(int(seed)))[0]
    return out


def chunk_rows(labels, hours, per_snapshot):
    """(signed dual rows, solve rows) for one chunk; per_snapshot[c] is one result per hour."""
    mu_rows, solve_rows = [], []
    for label, snaps in zip(labels, per_snapshot):
        for r in snaps:
            mu_rows.extend((r.snapshot, label, con, mu) for con, mu in r.signed_mu.items())
            solve_rows.append((r.snapshot, label, r.lam, r.load_shed_mw))
    return mu_rows, solve_rows


def process_tree_rss():
    """(live descendant processes of this one, total RSS in GB of this process plus them)."""
    parent = {}
    for d in Path("/proc").glob("[0-9]*"):
        try:
            parent[int(d.name)] = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError):
            continue
    mine = {os.getpid()}
    for _ in range(10):  # process tree depth is at most a few levels
        found = {p for p, pp in parent.items() if pp in mine} - mine
        if not found:
            break
        mine |= found
    kb = 0
    for p in mine:
        try:
            kb += int(next(l for l in (Path("/proc") / str(p) / "status").read_text().splitlines()
                           if l.startswith("VmRSS")).split()[1])
        except (OSError, StopIteration):
            continue
    return len(mine) - 1, kb / 1e6


def log_memory(what, t0, target, n_ctg):
    """One line: elapsed, contingency count, live pool workers, descendants, tree RSS (GB)."""
    alive = sum(p.is_alive() for p in target.workers)
    n_proc, gb = process_tree_rss()
    print(f"  [mem] {what}: t={time.time() - t0:.0f}s ctgs={n_ctg} live_workers={alive} "
          f"child_procs={n_proc} rss_tree={gb:.1f}GB", flush=True)


def n_contingencies(case):
    """Contingencies in the case's current screened record."""
    return len(json.loads(case.contingency_file.read_text())["contingencies"])


def solve_hours(case, target, bits, tag, t0=None):
    """Solve every config at the target's hours; grow the contingency set until it settles.

    Returns (per_snapshot, added contingency names)."""
    t0 = time.time() if t0 is None else t0
    added = []
    for rnd in range(1, MAX_AUGMENT_ROUNDS + 1):
        target.discovered.clear()
        _, per_snapshot = target.evaluate_detailed(bits.tolist())
        if not target.discovered:
            return per_snapshot, added
        found = sorted(target.discovered)
        added += found
        n_kept = augment_screened(case, found, f"hour_screen:{tag}")
        print(f"  chunk {tag}: +{len(found)} contingencies {found} -> {n_kept} kept; redoing",
              flush=True)
        target.restart()
        log_memory(f"chunk {tag} round {rnd} restarted", t0, target, n_kept)
    raise RuntimeError(f"chunk {tag} still finding contingencies after {MAX_AUGMENT_ROUNDS}")


def check_stamp(out, workers, names):
    """Write run_stamp.json (chunk size, starting contingency names) on a fresh folder.

    With existing parts, require the same chunk size and that the stamped contingencies are all
    still in the current set (augmentation only adds; a re-screen drops or renames some)."""
    stamp_file = out / "run_stamp.json"
    has_parts = any((out / "mu_cache").glob("part_*.parquet"))
    if not stamp_file.exists():
        if has_parts:
            raise RuntimeError(f"{out} has parts but no run_stamp.json; clear {out} and rerun")
        stamp_file.write_text(json.dumps({"workers": workers, "contingencies": sorted(names)}))
        return
    stamp = json.loads(stamp_file.read_text())
    missing = set(stamp["contingencies"]) - set(names)
    if has_parts and (stamp["workers"] != workers or missing):
        raise RuntimeError(f"{out} parts were made with workers={stamp['workers']} and "
                           f"{len(missing)} contingencies no longer in the case set; "
                           f"clear {out} and rerun")


def screen(case, snaps, configs, out, workers, threads):
    """Solve all hours in chunks of `workers` hours, one resumable part pair per chunk."""
    labels = list(configs)
    bits = np.stack([configs[k] for k in labels])
    mu_dir, solve_dir = out / "mu_cache", out / "solve_cache"
    for d in (mu_dir, solve_dir):
        d.mkdir(parents=True, exist_ok=True)
    names = [c["name"] if isinstance(c, dict) else c for c in
             json.loads(case.contingency_file.read_text())["contingencies"]]
    check_stamp(out, workers, names)
    (out / "configs.json").write_text(json.dumps({k: v.tolist() for k, v in configs.items()}))
    aug_file = out / "augmented.json"
    augmented = json.loads(aug_file.read_text()) if aug_file.exists() else {}
    t0, done = time.time(), 0
    for start in range(0, len(snaps), workers):
        part = f"part_{start:08d}.parquet"
        chunk = snaps[start:start + workers]
        if (mu_dir / part).exists() and (solve_dir / part).exists():
            done += len(chunk)
            continue
        with evaluator.SnapshotParallel(case, case.relief_buses(), True, threads, 1,
                                        snapshots=chunk) as target:
            log_memory(f"chunk {start} started", t0, target, n_contingencies(case))
            per_snapshot, added = solve_hours(case, target, bits, start, t0)
            log_memory(f"chunk {start} solved", t0, target, n_contingencies(case))
        mu_rows, solve_rows = chunk_rows(labels, chunk, per_snapshot)
        pd.DataFrame(mu_rows, columns=["hour", "config", "constraint", "mu"]).astype(
            {"mu": "float32"}).to_parquet(mu_dir / part)
        pd.DataFrame(solve_rows, columns=["hour", "config", "lam", "load_shed_mw"]).to_parquet(
            solve_dir / part)
        for n in added:
            augmented[n] = start
        aug_file.write_text(json.dumps(augmented, indent=1))
        done += len(chunk)
        rate = (time.time() - t0) / done
        print(f"  {done}/{len(snaps)} hours  {len(mu_rows)} duals  {rate:.1f} s/hour  "
              f"eta {rate * (len(snaps) - done) / 60:.1f} min", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("--months", nargs="+", required=True, help="e.g. 01 04 07")
    p.add_argument("--hours-file", help="only these hour-beginning timestamps, one per line")
    p.add_argument("--with-case-snapshots", action="store_true",
                   help="also solve the case's own snapshots (the paper's peak hours)")
    p.add_argument("--configs", default="none,all")
    p.add_argument("--workers", type=int, default=8, help="hours solved at once")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    case = registry.get(a.case)
    hours = None
    if a.hours_file:
        hours = [h for h in Path(a.hours_file).read_text().split("\n") if h.strip()]
    snaps = load_hours(a.months, hours=hours)
    if a.with_case_snapshots:
        snaps = case.snapshots() + snaps
    configs = config_vectors(case, a.configs)
    print(f"{case.name}: {len(snaps)} hours x {len(configs)} configs -> {a.out}", flush=True)
    screen(case, snaps, configs, Path(a.out), a.workers, a.threads)


if __name__ == "__main__":
    main()
