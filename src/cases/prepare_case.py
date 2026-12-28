"""Build the two inputs a sweep needs: the relief bus set, then the screened contingencies.

Both depend on where the case's queue sits, so a new queue gets its own pair rather than
inheriting another case's, and they must run in this order -- screening solves at the
case's recipe, and the recipe includes its relief set.

They run as one job because neither is long.  Relief selection is 806 configurations x the
case's snapshots, screening is 34, and both are spread over the whole node by the same
worker pool the sweep uses: 3.0-3.5 minutes at 40 cores on the ACTIVSg2000 cases, against a
sweep measured in hours.  A step whose output already exists is skipped, so re-running this
after adding only a queue costs only what is actually missing.

Usage:
    uv run python -m src.cases.prepare_case --case activsg2000_v12_lev0
    uv run python -m src.cases.prepare_case --case activsg2000_v12_lev0 --collect 200 --n-stress 16
"""

import argparse
import time

from src.cases import registry, screen_contingencies
from src.cases.texas import select_relief_set


def move_aside(case):
    """Rename the case's existing relief set, contingency lists and screened case to *.bak-<time>."""
    suffix = time.strftime(".bak-%Y%m%dT%H%M%S")
    for path in (case.relief_path(), case.contingency_file, case.screened_file,
                 case.data_dir / "draw_contingencies.json"):
        if path.exists():
            path.replace(path.with_name(path.name + suffix))
            print(f"{case.name}: moved {path.name} -> {path.name}{suffix}")


def prepare(case, collect, validate, n_stress, workers, seed, force=False):
    """Select the relief set and screen the contingencies, skipping whichever exists.

    `force` first moves the existing files aside so both steps run afresh.
    """
    if force:
        move_aside(case)
    if case.recipe.full_relief:
        print(f"{case.name}: full relief at every load bus, no relief set to select")
    elif case.relief_file is None:
        select_relief_set.select(case, collect, validate, seed, workers)
    else:
        print(f"{case.name}: relief set already at {case.relief_file.name}, skipping")

    if not case.screened_file.exists():
        screen_contingencies.screen(case, n_stress, workers, seed)
    else:
        print(f"{case.name}: contingencies already screened to "
              f"{case.screened_file.name}, skipping")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, help="a registered case name")
    parser.add_argument("--collect", type=int, default=400)
    parser.add_argument("--validate", type=int, default=200)
    parser.add_argument("--n-stress", type=int, default=32)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true",
                        help="move existing relief/contingency/screened files to *.bak and redo")
    args = parser.parse_args()
    prepare(registry.get(args.case), args.collect, args.validate, args.n_stress,
            args.workers, args.seed, args.force)


if __name__ == "__main__":
    main()
