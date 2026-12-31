# Job queue

Jobs of 30 minutes or more. Start off-hours (weekdays 5pm-9am, weekends) unless a decision blocks them. Each entry: what, why, command, estimated wall time, prerequisites, status.

## Submitted

### levfull sampling run, cobuild law at within-group correlation 0.10
- **Why:** realistic correlated example for the paper (historical same-fuel, same-county correlation is about 0.1; mrf_cobuild at coupling 2.0 gives 0.46 and stays as the strong case).
- **Prerequisite:** done 2026-12-17: law built (coupling 0.797 solved in build_law from target 0.10; exact_mean_corr 0.09999), code reviewed (no blockers; fixes applied), SAMPLE_LAWS=['mrf_cobuild_r010'], LINKS=1.
- **Command:** `uv run python -m src.sweeps.submit_cluster` (queues 1 h prep, then one 1 h mcmc link: `--law mrf_cobuild_r010 --max-hours 0.8 --rounds 160 --screened`, 40 CPUs).
- **Size:** 160 rounds x 256 chains = 40,960 draws, ~10 min sampling plus prep (relief and screening not yet present). se of P(m <= t) <= 0.0025 at n = 40,960, so law shifts of $8-127/MWh are resolved; the bernoulli comparison uses the existing run.
- **Status:** submitted on the cluster 2026-12-17 evening (with a matching bernoulli_lmp run), together with the lev20g enumeration. Check outputs when done.

### lev20g full enumeration (new 20-project queue, 4 whole levfull groups)
- What: prep (relief + screening, ~4 min) + full 2^20 enumeration (~3.2 h on 40 cores at 11 ms/config, estimate from lev0) + target-cache reduction (<=2 h).
- Setup: committed and pushed on cobuild-r010 (663a7b5). On the cluster: `git pull`, then on the login node `uv run python -m src.sweeps.submit_cluster`. CASES now lists both activsg2000_v12_levfull (MCMC, two laws: mrf_cobuild_r010 -> mcmc/mrf_cobuild_r010, bernoulli -> mcmc/bernoulli_lmp, 160 rounds x 256 = 40,960 draws each, separate 1 h jobs; new folder keeps the existing 8.6M-draw mcmc/bernoulli run untouched; both also write snapdual/ and lam/ per-snapshot signed duals and lambda) and activsg2000_v12_lev20g, so one command queues both chains (prep -> sweep -> target for lev20g; prep -> mcmc for levfull). To run lev20g only, set CASES = ["activsg2000_v12_lev20g"].
- Planned wall time (dry-run): lev20g 525 chunks, ~3.2 h sweep (30 h limit) + ~4 min prep + target reduction (<=2 h limit); levfull prep + 2 x <=0.8 h MCMC.
- Stored per (config, snapshot): `snapdual_cache/` (id, snapshot, constraint, signed mu, float32; ~48M rows, est. ~0.3 GB) and `lam` (system energy price) in `snapmax_cache/`; mu_cache keeps the snapshot average. Any bus LMP = `src.model.lmp_reconstruct.reconstruct_lmp(lam, signed mu, constraint_rows(ptdf, ids), ref_index)`; verified against EGRET's LMP, max abs error 5e-8 $/MWh. target_cache `one_lmp` stays NaN (not built from this).
- Status: submitted on the cluster 2026-12-17 evening. Check outputs when done.

## Running (cluster) — waiting on results

## Ready to submit

### series25 full-day UC with N-1 contingencies, 12 price-check dates (cluster)
- **Why:** see how much of the gap between model price and ERCOT system lambda, and the missing spikes, comes from contingency limits. The no-contingency runs are `results/texas2k_series25/uc_day/<date>_summary.json` (and `_lam_commit.csv`).
- **What:** one job per date (`ucday-ctg-<date>`) plus one merge job `ucday-screened-texas2k_series25` (afterany on the 12, 1 cpu, 10 min, `src.cases.merge_screened --tag _ctg --dates <the 12>`; errors before touching existing files if a date file is missing), `src.sweeps.uc_day_run --battery-scale mora --contingencies all --tag _ctg`: every non-bridge N-1 branch outage (4,509), enforced lazily in the MIP and in the fixed-commitment LP that gives lambda and mu.
- **Local test, 2025-01-15:** 284 s wall (MIP 250 s, LP 33 s), 5.6 GB peak, 1 Gurobi thread. Requested per job: 6 cpus (12 GB at 2 GB per cpu), 2 h limit, MIP time limit 3600 s.
- **Command:** on the cluster `git pull` (branch cobuild-r010), copy `data/ercot/` and `data/texas2k_series25*` (not tracked, see below), then `uv run python -m src.sweeps.submit_cluster` (UC_DAY_CTG=True submits only these 12 jobs; set it back to False for other jobs).
- **Untracked inputs on the cluster:** `data/texas2k_series25.json`, `data/texas2k_series25/hour_snapshots/`, `data/ercot/{rtm_spp_hubavg_2025.parquet,thermal_offer_stats.parquet,mora_storage_2025.csv}` (data/ercot/ is gitignored): `rsync -avm --include='data/' --include='data/texas2k_series25.json' --include='data/texas2k_series25/***' --include='data/ercot/' --include='data/ercot/rtm_spp_hubavg_2025.parquet' --include='data/ercot/thermal_offer_stats.parquet' --include='data/ercot/mora_storage_2025.csv' --exclude='*' ./ wwheele1@login.vacc.uvm.edu:pcm_congestion_sensitivity/`
- **Output:** `results/texas2k_series25/uc_day/<date>_ctg_{summary.json,lam_commit.csv,supply.csv,unit_commit.csv,unit_curves.json,screened.json}` (screened.json: contingencies whose rows are in the final model, every row as [hour, id, stage, LP dual]); the merge writes `data/texas2k_series25/screened.json` and `contingencies.json` (union over dates; existing files moved to .bak). Summary has `audit` (independent dense double-precision LODF check of all 4,509 contingencies, 24 hours, rows not carried: `worst_overload_pu` must be <= 1e-4, `max_loading`, `n_over`, `lodf_vs_egret_max_diff_pu`), `n_screened_*`, `active_ctg_rows_per_hour`, `n_contingencies`, `mip_s`, `lp_s`.
- **Copy back:** `rsync -avm --include='results/' --include='results/texas2k_series25/' --include='results/texas2k_series25/uc_day/' --include='results/texas2k_series25/uc_day/*_ctg_*' --include='results/texas2k_series25/uc_day/*_ctg_screened.json' --include='data/' --include='data/texas2k_series25/' --include='data/texas2k_series25/screened.json' --include='data/texas2k_series25/contingencies.json' --include='slurm/' --include='slurm/ucday-*' --exclude='*' wwheele1@login.vacc.uvm.edu:pcm_congestion_sensitivity/ ./`
- **Status:** ready 2026-12-31, not submitted.

### levfull sampling run, mrf_cobuild at coupling 2.0 (strong case)
- **Why:** no stored levfull mrf_cobuild run exists (only bernoulli), so the strong case cannot yet be compared with the realistic one on the full queue.
- **Size:** 160 rounds x 256 = 40,960 draws, same as the r010 run (<= 0.8 h sampling, 40 cores); writes mcmc/mrf_cobuild, snapdual/ and lam/.
- **Command:** on the cluster `git pull` on branch `cobuild-r010`, then `uv run python -m src.sweeps.submit_cluster` (settings now CASES=[levfull], SAMPLE_LAWS=['mrf_cobuild']; prep is skipped if last night's prep files are there).
- **Status:** ready 2026-12-18; the earlier 27 h estimate was the old time-budget sizing.

## Done (cluster)

### levfull rerun under the curtailable-renewables model: hour screen, hour selection, main run (cluster, one chained submit)
- **DONE 2026-12-30, synced.** Select (rerun after 5da60b0 fix) chose 293 hours, identical to the local run; draws 7613428-30 and merge 7613431 complete: each law 58,600 solves (293 hours x 200 draws), no missing hours, no NaN prices; wall 50 / 41 / 34 min (bernoulli / r010 / cobuild 2.0). Next: compare main_run_v2 with main_run.
- **Copy back (one command, run from the local repo root):** `rsync -avm --exclude='part_*' --include='results/' --include='slurm/' --include='slurm/*-7608*' --include='results/activsg2000_v12_levfull/' --include='results/activsg2000_v12_levfull/hour_screen_2025_full_v2/***' --include='results/activsg2000_v12_levfull/main_run_v2/***' --include='data/' --include='data/activsg2000_v12_levfull/' --include='data/activsg2000_v12_levfull/main_run_hours_v2.csv' --include='data/activsg2000_v12_levfull/*.json' --exclude='*' wwheele1@login.vacc.uvm.edu:pcm_congestion_sensitivity/ ./`
- **Why:** base wind/solar are now derated by the hourly capacity factor and curtailable at -$25/MWh (`Recipe.curtailable_renewables`, set for levfull and lev20g); all earlier levfull hourly results are stale (67% of the annual average sat at the $3,500 cap). Old results stay for comparison; the chain writes `_v2` outputs.
- **Contingency set:** no re-screen. The hour screen and the draw jobs check every dropped contingency against each solution and add violators (check-union-augment), so a set built under the old model is made exact under the new one at run time; the cluster's relief set and `screened.json` are reused.
- **Command (one, from the cluster):** `git pull && uv run python -m src.sweeps.submit_cluster` (settings: HOUR_SCREEN=True, HOUR_CHAIN=True). It submits the chain with `sbatch --parsable` dependencies: hour screen (8 builds, 8,734 hours, out `hour_screen_2025_full_v2`) -> merge (afterany) -> `select_hours` job (afterok:merge; --n 300 --uniform-share 0.1 --seed 20260101, 2 cpus, 30 min, writes `main_run_hours_v2.csv`) -> three 40-core draw jobs, one per law (afterok:select; 200 draws per law per hour, seed 20250101, 2 h limit) -> one merge. The draw array is sized from SELECT_N=300, so the CSV need not exist at submit time. Prep is skipped when files are present. The steps still work alone: HOUR_CHAIN=False (screen+merge only), then HOUR_SCREEN=False, HOUR_DRAWS=True.
- **Estimate:** step 1 about 73 core-h, ~2.7 h on 40 cores (limit 4 h; old run: same). Draws: old run took 417 s wall per law, 16,000-16,750 core-s (4.5 core-h) per law, 60,000 solves; expect under 0.5 h wall. Total about 3.5 node-hours of 40 cores for step 1, 3 x 0.5 for step 3.
- **Output:** `results/activsg2000_v12_levfull/hour_screen_2025_full_v2/`, `data/activsg2000_v12_levfull/main_run_hours_v2.csv`, `results/activsg2000_v12_levfull/main_run_v2/<law>/` (mu_cache, solve_cache, timing_cache, draws.npy, meta.json, run_summary.json).
- **Dry run (local, 2 hours, 2 builds):** screen, merge, select_hours and hour_draws hand off correctly; on 2025-12-17 03:00 the no-queue build has 15 of 24 duals at the cap (old: 26 of 33), bernoulli draw builds 0 at cap.
- **Status:** submitted 2026-12-29: hours 7608530 (re-solves ~6000 deleted hours, ~1.5-2 h), merge 7608531, select 7608532, draws 7608533-35, merge 7608536.


### levfull main run: 300 hours x 200 builds x 3 laws (cluster)
- **What:** 300 importance-sampled 2025 hours (`data/activsg2000_v12_levfull/main_run_hours.csv`: hour, pi, HT weight 1/pi, score; scores from all 8 screen builds, uniform share 0.10, seed 20260101, Poisson draw, 8,722 screened hours after dropping 2025-04-17 00-05 and 2025-12-18 01-06) x 200 common builds per law x laws bernoulli, mrf_cobuild_r010, mrf_cobuild (coupling 2.0). 60,000 solves per law, 180,000 in all. Same 200 builds at every hour within a law (seed 20250101).
- **Command:** on the cluster `cd pcm_congestion_sensitivity && git pull && uv run python -m src.sweeps.submit_cluster` (branch cobuild-r010, commit see below; settings submit three 40-core jobs, one per law, in parallel, 2 h limit each, then one merge). Relief set and screened list already on the cluster from the hour screen; the draw job seeds its private contingency list from the screen-grown `contingencies.json`. Resumable by chunk.
- **Output:** `results/activsg2000_v12_levfull/main_run/<law>/` with mu_cache (signed mu), solve_cache (lam, load shed; LMPs rebuilt with lmp_reconstruct), timing_cache (per hour, build: setup_s, solve_s, check_s), draws.npy, meta.json, run_summary.json (start/end, wall_s, workers, node list, SLURM ids, solves, total_core_s).
- **Estimate:** local 2 hours x 20 builds on 8 workers: 40 solves in 20 s wall including contingency redo from a borrowed screened list; per-solve median 0.08 s, mean 0.33 s, solve + check mean 0.84 s on 5 solves per worker. Planning 0.6 core-s per solve incl. new-hour setup: 10 core-h per law, ~0.25 h on 40 cores (0.4 h with slowdown); three laws in parallel on three nodes.
- **Copy back:** `rsync -av --exclude='part_*' --include='*/' --include='*.parquet' --include='*.json' --include='*.csv' --include='*.npy' --exclude='*' wwheele1@login.vacc.uvm.edu:pcm_congestion_sensitivity/results/activsg2000_v12_levfull/main_run/ results/activsg2000_v12_levfull/main_run/`
- **Status:** done 2026-12-22 on the cluster; synced to `results/activsg2000_v12_levfull/main_run/`.

### levfull full-year hour screen (2025, 8,734 hours x 8 build outcomes) (cluster)
- **Purpose:** per-hour price scores on the 195-project queue, to choose hours by importance sampling.
- **Builds:** none, all, 3 draws of bernoulli (seeds 1-3), 3 draws of mrf_cobuild_r010 (seeds 1-3).
- **Command:** `uv run python -m src.sweeps.hour_screen --case activsg2000_v12_levfull --months 01 02 03 04 05 06 07 08 09 10 11 12 --configs none,all,draw:bernoulli:1,draw:bernoulli:2,draw:bernoulli:3,draw:mrf_cobuild_r010:1,draw:mrf_cobuild_r010:2,draw:mrf_cobuild_r010:3 --workers 40 --out results/activsg2000_v12_levfull/hour_screen_2025_full`; on the cluster `git pull` on cobuild-r010, then `uv run python -m src.sweeps.submit_cluster` (settings submit relief+screen prep if absent, the screen, and the merge).
- **Estimate:** local 4 hours x 8 builds took ~40 core-s per hour including new-hour contingency checking; planning 30 core-s per hour -> ~73 core-h, ~2.7 h on 40 cores (full-node slowdown included); time limit 4 h. Prep job (relief + screen) up to 1 h if the cluster lacks the files. Resumable by chunk.
- **Copy back:** `rsync -av --exclude='part_*' --include='*/' --include='*.parquet' --include='*.json' --include='*.csv' --exclude='*' wwheele1@login.vacc.uvm.edu:pcm_congestion_sensitivity/results/activsg2000_v12_levfull/hour_screen_2025_full/ results/activsg2000_v12_levfull/hour_screen_2025_full/`
- **Status:** done on the cluster; synced to `results/activsg2000_v12_levfull/hour_screen_2025_full/`.

### lev20g full-year hour screen (2025, 8,734 hours × 7 build outcomes)
- **Purpose:** find every hour and constraint with high congestion, to choose and weight the hours kept (see discussion log 2026-12-18).
- **Command:** `uv run python -m src.sweeps.hour_screen --case activsg2000_v12_lev20g --months 01 02 03 04 05 06 07 08 09 10 11 12 --configs none,all,draw:bernoulli:1,group:0,group:1,group:2,group:3 --workers 8 --out results/activsg2000_v12_lev20g/hour_screen_2025_full`
- **Estimate:** about 3.4 h (1.4 s per hour from the 200-hour screen), 8 cores, memory within budget at 8 workers. Resumable by chunk. Grows `data/activsg2000_v12_lev20g/screened.json` and `contingencies.json` in place.
- **Status:** done 2026-12-18 on the cluster (about 70 min); merged files copied to `results/activsg2000_v12_lev20g/hour_screen_2025_full/`, complete (8,734 hours × 7 outcomes). The cluster screen grew its contingency list (`augmented.json`); local `data/activsg2000_v12_lev20g/` lists not yet reconciled with it.
- **Missing hours:** 2025-03-09 01:00 (daylight saving) and all of 2025-12-04 (absent in one ERCOT dataset).

### lev20g 50-hour shift-model ground truth (cluster)
- **What:** 50 hours of 2025 × 20,000 common Bernoulli draws; tests whether the shared-weights + hourly-shift model needs only a few solves per hour when hours are many.
- **Status:** done 2026-12-21; synced; analyzed (shift_vs_hours.csv).

### lev20g consecutive-hours weight test (cluster)
- **What:** 5 whole days (2025-03-21, 04-12, 05-10, 11-18, 12-17; highest daily congestion score, one per month, no bad or incomplete days) = 120 consecutive hours x the first 2,000 of the 50-hour job's Bernoulli draws (same seed, pool of 20,000) = 240,000 solves; tests whether neighboring hours share the weights of mu_c(x,h) ~ f(a_h + w_h.x).
- **Command:** on the cluster `git pull` on cobuild-r010 (commit 71f8ae1), then `uv run python -m src.sweeps.submit_cluster` (settings submit only this job plus the merge).
- **Estimate:** ~0.19 h on 40 cores (3.7 core-h at 55 core-ms plus contingency checking on new hours); time limit 25 min.
- **Output:** `results/activsg2000_v12_lev20g/hour_draws_runs/` (own screened set seeded from draw_contingencies.json).
- **Status:** done 2026-12-21; synced (120 hours x 2,000 draws, draws match the 50-hour job); analysis running.

## UC vs dispatch with relief, 10-27 and 12-17
- **Why:** check that the Aug 18 agreement (Δ mu corr 0.94, slope 0.93) holds on a median day and on Dec 17, where agreement without relief was poor.
- **Command:** `OMP_NUM_THREADS=1 uv run python -m src.sweeps.uc_vs_dispatch --days 2025-10-27,2025-12-17 --n-builds 10 --workers 3 --out results/activsg2000_v12_levfull/uc_vs_dispatch_relief --relief-from results/activsg2000_v12_levfull/uc_vs_dispatch`, then `uv run python -m src.sweeps.uc_vs_dispatch_compare --sub uc_vs_dispatch_relief`
- **Size:** 22 tasks, 3 workers (about 7 GB each), about 60-75 min. Start off-hours (after 17:00).
- **Status:** done 2026-12-23 22:15 (45 min). Δmu corr 0.94/0.99/0.87 (08-18/10-27/12-17), slopes 0.92/0.85/1.00; 12-17 levels corr 0.58 and ΔLMP corr 0.29 disagree; 77 "terminating with monitored violations" warnings not yet attributed.

## UC vs dispatch rerun, 200 violations per iteration (08-18, 10-27, 12-17)
- **Why:** the earlier UC solves used EGRET's default of 5 violations per iteration, which can stop the contingency loop early; fixed in src/sweeps/uc_vs_dispatch.py:176 (Dec 17 no-build UC: 460 s -> 151 s).
- **Out:** results/activsg2000_v12_levfull/uc_vs_dispatch_v200 (old results kept).
- **Status:** done 2026-12-24 09:22 (71 min). Little change: Δmu corr 0.95/0.98/0.81; 12-17 ΔLMP corr 0.29->0.47, slope 0.30->0.75; 12-17 level corr still 0.58.

## Battery full-day vs hourly dispatch (6 days x 5 builds, full contingencies)
- **Why:** test whether single-hour solves can represent built batteries: one resource per battery with p in [-P,+P] and a convex cost with slopes v_t*eta_c (charge) and v_t/eta_d + 15 (discharge, $/MWh; rounded CAISO 2026 proposed default storage variable operations cost, 14.74), v_t = dual of the state-of-charge balance. Reference is a 24 h LP with continuous charge and discharge variables and the same wear cost per MWh discharged (no binaries, no mode fixing). Compares per-hour mu and LMP from (a) full-day, (b) b_exact_v: hourly with exact v_t only, (c) c_free: hourly with batteries as free generators. Batteries: 2 h, round trip 0.85, SOC 50% start and >= 50% end.
- **Days:** 2025-05-12 (highest mean solar Mar-May), 2025-02-20 (highest daily peak load Dec-Feb), 2025-03-06 (highest mean wind in shoulder months), 2025-08-18 (summer peak), 2025-10-27 (median day), 2025-12-17 (poor agreement before).
- **Command:** `uv run python -m src.sweeps.submit_cluster` with `BATTERY_COMPARE = True` (or `uv run python -m src.sweeps.battery_compare --case activsg2000_v12_levfull --days <6 days> --n-builds 5 --workers 4 --out results/activsg2000_v12_levfull/battery_compare`).
- **Size/Estimate:** 30 full days. Local base-only (no contingencies) at DEG_COST 14.74: full-day LP 48-98 s, 4.1-4.5 GB peak RSS (full day plus hourly solves). Memory with full contingencies is unmeasured (earlier UC runs needed 21-31 GB per day), so 2 workers per 40-core node (32 GB each, node 80 GB). First submission is a single (day, build) timing job (`BATTERY_TIMING_ONLY = True`, 2025-08-18, 1 task); then set BATTERY_TIME (currently a placeholder) and `BATTERY_TIMING_ONLY = False` for the 30-task run.
- **Prerequisites:** screened.json and relief set for the case; `main_run/mrf_cobuild_r010/{draws.npy,mu_cache.parquet}`.
- **Known limit:** at hours where a battery sits exactly at 0 or its power limit the hourly duals are non-unique; the meta files give the objective gap of the full-day point pinned in the hourly solve for those hours. v < 0 occurs (counted in `v_negative`) and is not clipped. Energy-limit violations in the b_exact_v hourly outputs are alternative optima at equal cost (the hourly problem has no energy coupling).
- **Status:** ready, not submitted.
