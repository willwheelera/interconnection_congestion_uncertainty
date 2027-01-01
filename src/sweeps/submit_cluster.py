"""Submit a congestion-dual sweep to the cluster, together with its preparation jobs.

Edit the settings below, then run it:

    uv run python -m src.sweeps.submit_cluster

Each case becomes a short chain of Slurm jobs:

    prepare_case -> sweep x LINKS -> build_target_cache

`prepare_case` selects the relief bus set and then screens the contingencies, skipping
whichever already exists; it is one job because neither step is long.  Both depend on the
queue, so a new queue gets its own pair rather than inheriting another case's.

`PREP_ONLY` stops after that job: it submits only relief selection and screening, not the
sweep -- for a case (such as the 2^28 q28 queue) whose sweep strategy is decided only once
its screened contingency set is known.

A `sample_only` case (the full leveraged queue, 2^195) is never enumerated.  After the same
preparation job it runs `sampling.mcmc_sweep` instead of `enumerate_configs`: one resumable
MCMC chain per law in `SAMPLE_LAWS`, each self-stopping at `MCMC_MAX_HOURS` and picked up by
the next link from its `state.json`.  There is no target reduction -- the sampler writes its
own per-round output.  Its stored laws (`data/<case>_law_*.json`, built locally by
`sampling.build_laws_mcmc` and tracked like the relief set) must be synced to the cluster.

The sweep skips chunks that are already cached, so a job stopped at the walltime is
continued by the next link, and a case whose enumeration is already complete gets only the
reduction.  The enumeration links are chained rather than run side by side: a screened sweep
rewrites its own contingency set as it discovers binders, and two jobs on one case would race
for that file.  The MCMC laws instead run side by side -- each grows its own per-law screened
set (`mcmc_sweep.per_law_case`), so they share no mutable file -- while the links within a
law stay chained.  Cores are filled by the worker pool within a job.

There is no audit job.  The sweep checks every solve against the contingencies screening
dropped and grows its set whenever one is violated, so the cache is exact when it is
written rather than after something confirms it.
"""

import json
import math
import subprocess
from pathlib import Path

from src.cases import registry
from src.paths import REPO_ROOT
from src.sweeps.enumerate_configs import CHUNK

# ----------------------------------------------------------------- settings

# Both cases are queued by one run: levfull is MCMC-sampled (SAMPLE_LAWS) and lev20g, its
# 20-project cut, is fully enumerated (2^20 configs, ~3.2 h at MS_PER_CONFIG plus ~4 min
# prep).  Each case needs its data/<case>/queue.json and laws synced to the cluster.
CASES = ["activsg2000_v12_levfull"]   # see src/cases/registry.py

PARTITION = "general"
# Cores per task.  The evaluator fills them with single-threaded workers: CPUS // 8 on
# each of the 8 snapshot queues, dividing that snapshot's configurations between them.
# More than one worker per snapshot costs a little dual accuracy on non-peak constraints
# -- see the reproducibility note in src/README.md -- so set this to 8 to avoid it.
CPUS = 40
LINKS = 1                 # chained sweep jobs per case, each continuing the last

# Walltimes.  Only the sweep is long, and an inflated request costs queue priority for
# nothing.  Preparation is 840 configurations x the case's snapshots against the full N-1
# set at ~1 s a solve, spread over the node: minutes at 40 cores, and the hour is margin
# for a smaller allocation.
SWEEP_TIME = "30:00:00"   # per link; must be under the partition's cap
PREP_TIME = "0:30:00"     # screening at full relief: ~34 configs x 8 snapshots, est. 3-5 min at 40 cores (46 s for 4 configs on 16 workers locally)
FORCE_HOUR_PREP = False   # True re-screens on every submit (moves inputs to *.bak-<time>), invalidating hour screens

SCREENED = True           # solve the screened N-1 set, growing it as the sweep runs
HOUR_SCREEN = False       # submit only the full-year hour screen (src.sweeps.hour_screen)
HOUR_DRAWS = True        # submit only the hour-draws job (src.sweeps.hour_draws)
HOUR_RUNS = False         # with HOUR_DRAWS: the consecutive-hour runs job instead of the 50 hours
UC_DAY_CTG = True         # submit only one full-day UC with all N-1 contingencies per UC_DAY_DATES date (src.sweeps.uc_day_run), then the merge job
UC_DAY_RESERVES = False  # submit only the same full-day UC plus ERCOT reserves for UC_DAY_RESERVE_DATES (no merge job)
BATTERY_COMPARE = False   # submit only the battery full-day vs hourly comparison (src.sweeps.battery_compare)
HOUR_CHAIN = True         # with HOUR_SCREEN: one submit chains screen -> merge -> select_hours -> main-run draws
PREP_ONLY = False         # submit only relief selection + screening, not the sweep
DRY_RUN = False        # True prints the sbatch commands instead of submitting

# Sample-only cases (sample_only in the registry) draw from these laws by MCMC instead of
# enumerating.  Each law is a resumable chain that self-stops at MCMC_MAX_HOURS -- set a
# little under SWEEP_TIME so the checkpoint is written before Slurm kills the job.  The
# laws must be built first, locally: `python -m src.sampling.build_laws_mcmc --case <name>`.
# SAMPLE_OUT_NAMES gives a law's results folder where it must not be the law name: the old
# 8.6M-draw bernoulli run (no lambda / signed duals) lives in mcmc/bernoulli with a resumable
# state.json, so the matching iid run for the LMP comparison goes to mcmc/bernoulli_lmp.
SAMPLE_LAWS = ["mrf_cobuild"]
SAMPLE_OUT_NAMES = {"bernoulli": "bernoulli_lmp"}
MCMC_MAX_HOURS = 0.8
MCMC_ROUNDS = 160         # rounds of --chains (256) draws each: 40,960 exact draws
MCMC_TIME = "1:00:00"     # per link, the sampling jobs only
MERGE_CPUS = 4            # merge jobs stream one part at a time

# Hour screen: every hour of 2025 solved at HOUR_CONFIGS, one job per case on one node with
# a worker per core.  Never split by month: it grows the case's screened.json and
# contingencies.json in place.  ~0.3 s per hour at 40 workers (1.4 s at 8 locally), so 8,734
# hours take about 45 min to 1 h; the limit leaves margin for contingency-augmentation redos.
# The job resumes from its part folders if it is stopped.
HOUR_MONTHS = [f"{m:02d}" for m in range(1, 13)]
HOUR_CONFIGS = ("none,all,draw:bernoulli:1,draw:bernoulli:2,draw:bernoulli:3,"
                "draw:mrf_cobuild_r010:1,draw:mrf_cobuild_r010:2,draw:mrf_cobuild_r010:3")
HOUR_OUT = "hour_screen_2025_full_v2"   # curtailable-renewables model; under results/<case>/
SELECT_N = 300           # hours selected by the chain's select_hours job (sizes the draws array)
SELECT_ARGS = ["--n", str(SELECT_N), "--uniform-share", "0.1", "--seed", "20260101"]
SELECT_TIME = "0:30:00"
SELECT_CPUS = 2
HOUR_TIME = "5:00:00"   # full relief, 8 builds: ~30 core-s per hour x 1.75 (full vs 14-bus relief) -> ~3.2 h at HOUR_WORKERS=40, +50%
HOUR_WORKERS = 40       # full relief peaks at 0.84 GB per worker (112 contingencies), ~34 GB of 80 GB

# Hour draws: the hours in data/<case>/draw_hours.json, each solved at the same DRAW_N draws of
# DRAW_LAW (seed DRAW_SEED in hour_draws).  One job on one node: groups of CPUS // 4 hours at a
# time, 4 workers per hour.  Cost is DRAW_MS_PER_SOLVE core-ms per solve on a settled
# contingency list (measured 44 locally, 55 as planned); the limit is ~4x the estimate.
DRAW_N = 200
DRAW_LAWS = ["bernoulli", "mrf_cobuild_r010", "mrf_cobuild"]   # one job and output folder each when several
DRAW_HOURS_FILE = "main_run_hours_v2.csv"   # under data/<case>/; a .json {"hours": [...]} also works
DRAW_OUT = "main_run_v2"     # under results/<case>/
DRAW_MS_PER_SOLVE = 1050.0  # levfull full relief: 600 (14-bus relief) x 1.75 median-solve slowdown
DRAW_TIME = "3:00:00"

# Consecutive-hour runs (HOUR_RUNS): the 5 days of data/<case>/draw_hour_runs.json (120 hours), the
# first RUNS_N of the DRAW_N-draw pool above, so draws match the 50-hour job.  Estimate: solves at
# DRAW_MS_PER_SOLVE core-ms plus ~RUNS_CHECK_H h for checking contingencies on the new hours;
# limit ~2x the estimate.
RUNS_N = 2000
RUNS_OUT = "hour_draws_runs"
RUNS_CHECK_H = 0.1
RUNS_TIME = "0:25:00"

# Battery comparison (src.sweeps.battery_compare): full-day LP with batteries vs hourly solves,
# BATTERY_DAYS x BATTERY_BUILDS builds, full contingency handling.  One process per (day, build);
# BATTERY_WORKERS is set by memory (2 GB per core): a full day with contingencies needs
# BATTERY_GB_PER_WORKER, so a 40-core node (80 GB) runs BATTERY_WORKERS in parallel.
BATTERY_DAYS = "2025-05-12,2025-02-20,2025-03-06,2025-08-18,2025-10-27,2025-12-17"
BATTERY_BUILDS = 5
BATTERY_GB_PER_WORKER = 32
BATTERY_WORKERS = 2
BATTERY_TIMING_ONLY = True        # first submission: one (day, build) with full contingencies, to measure time and memory
BATTERY_TIMING_DAY = "2025-08-18"
BATTERY_OUT = "battery_compare"   # under results/<case>/
BATTERY_TIME = "12:00:00"         # PLACEHOLDER: set from the timing job (30 tasks / BATTERY_WORKERS x time per task)

# Full-day UC with contingencies (UC_DAY_CTG): one job per date, own node share.  Memory is set
# through the core count (2 GB per core), as for the battery comparison.  Sized from the local
# 2025-01-15 run (284 s, 5.6 GB, 1 Gurobi thread): 12 GB and 2 h leave margin for heavier months.
UC_DAY_DATES = ["2025-01-15", "2025-02-19", "2025-03-19", "2025-04-16", "2025-05-14", "2025-06-18",
                "2025-07-16", "2025-08-20", "2025-09-17", "2025-10-15", "2025-11-19", "2025-12-17"]
UC_DAY_GB = 12
UC_DAY_TIME = "2:00:00"
UC_DAY_TIMELIMIT = 3600   # MIP time limit inside the job (s); local Jan 15: 284 s wall, 5.6 GB
UC_DAY_TAG = "_ctgw"      # rerun with regional wind capacity factors and the 121-unit MORA-scaled battery fleet
UC_DAY_ARGS = ["--battery-scale", "mora", "--contingencies", "all", "--tag", UC_DAY_TAG]

# Reserve test (UC_DAY_RESERVES): same runs plus the ERCOT ancillary service requirement; needs the AS plan CSV.
UC_DAY_RESERVE_DATES = ["2025-01-15", "2025-02-19"]
UC_DAY_RESERVE_TAG = "_ctgr"
UC_DAY_RESERVE_TIME = "3:00:00"
AS_PLAN_CSV = REPO_ROOT / "data" / "ercot" / "as_plan" / "as_plan_2025.csv"

# TEST replaces the enumeration with one short job over a few hundred random
# configurations, written to results/<case>_random/.  Run it once on a new cluster:
# it exercises the module loads, the Gurobi license, and the solver in minutes.
TEST = False
TEST_CONFIGS = 200

# ---------------------------------------------------------------------------

SCRIPT = REPO_ROOT / "src" / "sweeps" / "vacc.slurm"

# Wall ms per configuration with the node filled as below, measured on the cluster rather
# than derived from a single worker: 11 ms for activsg2000_v12_lev0 at 40 cores, screened.
#
# It is tied to CPUS and does not divide by the workers.  A solve is not all LP: the check
# on the contingencies screening dropped costs more than the LP it checks (8.7 ms against
# 11), and every part of it slows down as the node fills -- about 1.5x at one worker per
# physical core, from the all-core clock rather than from memory (see `model.dropped_flows`).
# A per-worker constant divided by the worker count therefore underestimates the sweep.
# Narrowing the check to single precision roughly halved it, so this now overestimates.
MS_PER_CONFIG = 11.0 if SCREENED else 570.0

SWEEP_ARGS = ["--screened"] if SCREENED else []
if TEST:
    LINKS, SWEEP_TIME = 1, "00:20:00"
    SWEEP_ARGS += ["--mode", "random", "--n", str(TEST_CONFIGS)]


def check_inputs(case):
    """Report what the case has, and fail before queueing if an input cannot be built."""
    for label, path in [("case", case.case_file), ("queue", case.candidates_file),
                        ("snapshots", case.snapshots_file)]:
        if path is None or not Path(path).exists():
            raise SystemExit(f"{case.name}: missing {label} file {path}")
    screen = (case.screened_file.name if case.screened_file.exists()
              else "to be screened" if SCREENED else "full N-1 set")
    print(f"{case.name}: queue {case.candidates_file.name} "
          f"| relief {'full relief' if case.recipe.full_relief else case.relief_file.name if case.relief_file else 'to be selected'} "
          f"| contingencies {screen}")


def remaining_chunks(case):
    """Chunks of the enumeration not yet cached, printed with a cost estimate."""
    total = math.ceil((1 << case.ngen) / CHUNK)
    done = len(list(case.mu_cache.glob("part_*.parquet"))) if case.mu_cache.exists() else 0
    workers_per_snapshot = max(1, CPUS // len(case.snapshots()))
    hours = (total - done) * CHUNK * MS_PER_CONFIG / 1000 / 3600
    print(f"  {done}/{total} chunks cached, {total - done} left at "
          f"{workers_per_snapshot} workers per snapshot -> ~{hours:.1f} h "
          f"over {LINKS} links of {SWEEP_TIME}")
    return total - done


def sbatch(name, module, case, walltime, depend=None, kind="afterok", args=(), cpus=None):
    """Submit one job of the chain and return its id, or a placeholder under DRY_RUN."""
    exports = f"ALL,JOB_MODULE={module},JOB_CASE={case.name}"
    argv = ["sbatch", "--parsable", f"--job-name={name}", f"--partition={PARTITION}",
            f"--cpus-per-task={cpus or CPUS}", f"--time={walltime}"]
    if depend:
        argv.append(f"--dependency={kind}:{depend}")
    argv += [f"--export={exports}", str(SCRIPT), *args]
    if DRY_RUN:
        print("  " + " ".join(argv))
        return f"<{name}>"
    job = subprocess.run(argv, cwd=REPO_ROOT, capture_output=True, text=True,
                         check=True).stdout.strip().split(";")[0]
    print(f"  {name}: job {job}")
    return job


def prepare(case, force=False):
    """Submit the preparation job when the case is missing either input, else None.

    `force` always submits it, with `--force` so prepare_case first moves the existing
    relief set, contingency list and screened case to *.bak.

    `prepare_case` decides for itself which of the two steps to run, so this only has to
    decide whether the job is needed at all.
    """
    if not force and (case.recipe.full_relief or case.relief_file is not None) and (case.screened_file.exists() or not SCREENED):
        return None
    return sbatch(f"prep-{case.name}", "src.cases.prepare_case", case, PREP_TIME,
                  args=["--force"] if force else ())


def submit_sweep(case, depend):
    """LINKS sweep jobs: the first waits on preparation, each on the one before it.

    Chained, never concurrent: each link resumes the cached chunks the last one left, and
    a screened sweep rewrites the case's contingency set as it runs.
    """
    kind = "afterok"
    for _ in range(LINKS):
        depend = sbatch(f"sweep-{case.name}", "src.sweeps.enumerate_configs", case,
                        SWEEP_TIME, depend=depend, kind=kind, args=SWEEP_ARGS)
        kind = "afterany"
    return depend


def submit_mcmc(case, depend):
    """One resumable MCMC chain per law for a sample-only case, the laws run side by side.

    Each law grows its own screened contingency set under its results/<case>/mcmc/<law>/
    (`mcmc_sweep.per_law_case`), so the laws share no mutable file and need not be serialized:
    every law's chain starts from preparation.  Within a law, LINKS jobs each resume the last
    one's `state.json` and sample another `MCMC_MAX_HOURS`; the first waits on preparation
    (`afterok`), every job after it on the one before (`afterany`, so a link that hits the
    walltime is still continued).
    """
    screened = ["--screened"] if SCREENED else []
    for law in SAMPLE_LAWS:
        args = ["--law", law, "--out-name", SAMPLE_OUT_NAMES.get(law, law), "--max-hours", str(MCMC_MAX_HOURS),
                "--rounds", str(MCMC_ROUNDS), *screened]
        link, kind = depend, "afterok"
        for _ in range(LINKS):
            link = sbatch(f"mcmc-{SAMPLE_OUT_NAMES.get(law, law)}-{case.name}", "src.sampling.mcmc_sweep", case,
                          MCMC_TIME, depend=link, kind=kind, args=args)
            kind = "afterany"
        submit_merge(case, link, f"mcmc/{SAMPLE_OUT_NAMES.get(law, law)}")


def submit_merge(case, depend, subdir=""):
    """Merge the part folders under results/<case>/<subdir> into single parquet files.

    Post-processing reads only merged files; parts stay for the run's own resume.  Chained
    on `afterany` so a partial run is merged too, and it rewrites whenever parts are newer.
    """
    return sbatch(f"merge-{case.name}", "src.sweeps.merge_parts", case, "1:00:00",
                  depend=depend, kind="afterany", args=[subdir] if subdir else [], cpus=MERGE_CPUS)


def submit_hour_screen(case, depend):
    """One hour-screen job on a full node, then a merge of its part folders."""
    args = ["--months", *HOUR_MONTHS, "--configs", HOUR_CONFIGS, "--workers", str(HOUR_WORKERS),
            "--out", f"results/{case.name}/{HOUR_OUT}"]
    job = sbatch(f"hours-{case.name}", "src.sweeps.hour_screen", case, HOUR_TIME,
                 depend=depend, args=args)
    return submit_merge(case, job, HOUR_OUT)


def submit_select_hours(case, depend):
    """Select SELECT_N hours from the merged hour screen into DRAW_HOURS_FILE; returns the job id."""
    args = ["--screen", f"results/{case.name}/{HOUR_OUT}", *SELECT_ARGS,
            "--out", f"data/{case.name}/{DRAW_HOURS_FILE}"]
    return sbatch(f"select-{case.name}", "src.sweeps.select_hours", case, SELECT_TIME,
                  depend=depend, args=args, cpus=SELECT_CPUS)


def submit_hour_draws(case, depend, n_hours=None):
    """One hour-draws job per law in DRAW_LAWS (each on its own full node), then one merge; prints the estimate."""
    runs = HOUR_RUNS
    hours_file = "draw_hour_runs.json" if runs else DRAW_HOURS_FILE
    n_draws, out, limit = (RUNS_N, RUNS_OUT, RUNS_TIME) if runs else (DRAW_N, DRAW_OUT, DRAW_TIME)
    if n_hours is None:
        path = case.data_dir / hours_file
        n_hours = len(json.loads(path.read_text())["hours"]) if hours_file.endswith(".json") else sum(1 for _ in open(path)) - 1
    solves = n_hours * n_draws
    core_h = solves * DRAW_MS_PER_SOLVE / 1000 / 3600
    wall_h = core_h / CPUS + (RUNS_CHECK_H if runs else 0.0)
    print(f"  hour draws: {n_hours} hours x {n_draws} draws = {solves} solves per law, "
          f"~{core_h:.1f} core-h = ~{wall_h:.2f} h on {CPUS} cores (limit {limit}), "
          f"{len(DRAW_LAWS)} laws on {len(DRAW_LAWS)} nodes")
    jobs = []
    for law in DRAW_LAWS:
        law_out = f"{out}/{law}" if len(DRAW_LAWS) > 1 else out
        args = ["--n-draws", str(n_draws), "--law", law, "--workers", str(CPUS),
                "--hours-file", hours_file, "--out", f"results/{case.name}/{law_out}"]
        if runs:
            args += ["--draw-pool", str(DRAW_N)]
        jobs.append(sbatch(f"draws-{law}-{case.name}", "src.sweeps.hour_draws", case, limit,
                           depend=depend, args=args))
    submit_merge(case, ":".join(jobs), out)


def submit_battery_compare(case, depend):
    """One battery-comparison job on one node; tasks run BATTERY_WORKERS at a time."""
    days, extra = (BATTERY_TIMING_DAY, ["--limit-tasks", "1"]) if BATTERY_TIMING_ONLY else (BATTERY_DAYS, [])
    args = ["--days", days, "--n-builds", str(BATTERY_BUILDS), "--workers", str(BATTERY_WORKERS),
            "--out", f"results/{case.name}/{BATTERY_OUT}", *extra]
    return sbatch(f"battery-{case.name}", "src.sweeps.battery_compare", case, BATTERY_TIME,
                  depend=depend, args=args, cpus=BATTERY_WORKERS * BATTERY_GB_PER_WORKER // 2)


def submit_uc_day_ctg(case):
    """One full-day UC job per date in UC_DAY_DATES, all N-1 contingencies enforced lazily, then
    one merge job (afterany, 1 cpu) that unions the per-date screened sets into the case's screened.json."""
    jobs = [sbatch(f"ucday-ctg-{date}", "src.sweeps.uc_day_run", case, UC_DAY_TIME,
                   args=["--date", date, "--timelimit", str(UC_DAY_TIMELIMIT), *UC_DAY_ARGS],
                   cpus=UC_DAY_GB // 2) for date in UC_DAY_DATES]
    sbatch(f"ucday-screened-{case.name}", "src.cases.merge_screened", case, "0:10:00",
           depend=":".join(jobs), kind="afterany", args=["--tag", UC_DAY_TAG, "--dates", *UC_DAY_DATES], cpus=1)


def submit_uc_day_reserves(case):
    """One full-day UC job per date in UC_DAY_RESERVE_DATES with --reserves ercot; no merge job, so
    screened.json is not overwritten."""
    if not AS_PLAN_CSV.exists():
        raise FileNotFoundError(f"{AS_PLAN_CSV} is missing; fetch the ERCOT AS plan first")
    args = ["--battery-scale", "mora", "--contingencies", "all", "--reserves", "ercot",
            "--tag", UC_DAY_RESERVE_TAG]
    for date in UC_DAY_RESERVE_DATES:
        sbatch(f"ucday-res-{date}", "src.sweeps.uc_day_run", case, UC_DAY_RESERVE_TIME,
               args=["--date", date, "--timelimit", str(UC_DAY_TIMELIMIT), *args], cpus=UC_DAY_GB // 2)


def submit_target(case, depend):
    """Reduce the sweep's per-dual cache to the scalar target every sampler reads.

    Chained on `afterany` so it still runs on whatever the last link cached: the
    reduction of a partial sweep still describes the configurations it covers.
    """
    merge = submit_merge(case, depend)
    sbatch(f"target-{case.name}", "src.sweeps.build_target_cache", case,
           "2:00:00", depend=merge, kind="afterany")


def main():
    (REPO_ROOT / "slurm").mkdir(exist_ok=True)
    if UC_DAY_CTG or UC_DAY_RESERVES:
        if UC_DAY_CTG:
            submit_uc_day_ctg(registry.get("texas2k_series25"))
        if UC_DAY_RESERVES:
            submit_uc_day_reserves(registry.get("texas2k_series25"))
        return
    for name in CASES:
        case = registry.get(name)
        check_inputs(case)
        if PREP_ONLY:
            if prepare(case) is None:
                print("  relief set and screened contingencies already present; "
                      "nothing to prepare")
            continue
        if BATTERY_COMPARE:
            submit_battery_compare(case, prepare(case))
            continue
        if HOUR_DRAWS:
            submit_hour_draws(case, prepare(case))
            continue
        if HOUR_SCREEN:
            print(f"  hour screen: {len(HOUR_MONTHS)} months x {HOUR_CONFIGS} -> {HOUR_OUT}")
            merge = submit_hour_screen(case, prepare(case, force=FORCE_HOUR_PREP))
            if HOUR_CHAIN:
                select = submit_select_hours(case, merge)
                submit_hour_draws(case, select, n_hours=SELECT_N)
            continue
        if case.sample_only:
            print(f"  sample-only: MCMC over {SAMPLE_LAWS}, {LINKS} links of "
                  f"{MCMC_TIME} ({MCMC_ROUNDS} rounds, <= {MCMC_MAX_HOURS} h each) per law")
            submit_mcmc(case, prepare(case))
            continue
        if TEST:
            print(f"  test job: {TEST_CONFIGS} random configs -> {case.name}_random")
            submit_sweep(case, prepare(case))
        elif remaining_chunks(case) == 0:
            print("  enumeration complete; submitting the reduction only")
            submit_target(case, None)
        else:
            submit_target(case, submit_sweep(case, prepare(case)))


if __name__ == "__main__":
    main()
