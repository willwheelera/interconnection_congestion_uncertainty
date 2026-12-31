"""Union per-date UC-day screened sets into a case's screened.json and contingencies.json.

Input: results/<case>/uc_day/<date><tag>_screened.json for each expected date (src.sweeps.uc_day_screen.screened_record).
Output: the case's screened_file (full case restricted to the union) and contingency_file
(same record layout as cases.screen_contingencies.write_screened).  Existing outputs are moved to *.bak.
"""
import argparse
import json
import time
from pathlib import Path

from src.cases import registry


def union_records(records) -> dict:
    """{contingency: {"n_configs_bound": days with a binding row, "max_mu": largest |dual|}} over per-date records."""
    out = {}
    for rec in records:
        stats = {}
        for _, cid, _, dual in rec["rows"]:
            parts = cid.split(":")
            if parts[0] == "ctg" and dual is not None:
                stats[parts[1]] = max(stats.get(parts[1], 0.0), abs(dual))
        for c in rec["contingencies"]:
            e = out.setdefault(c, {"n_configs_bound": 0, "max_mu": 0.0})
            e["n_configs_bound"] += c in stats
            e["max_mu"] = max(e["max_mu"], stats.get(c, 0.0))
    return out


def move_to_bak(path: Path) -> None:
    """Rename an existing file to <name>.bak-<time>."""
    if path.exists():
        path.rename(path.with_name(f"{path.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}"))


def merge(case, files) -> int:
    """Write case.screened_file and case.contingency_file from per-date record files; return the kept count."""
    missing = [str(f) for f in files if not Path(f).exists()]
    if missing:
        raise FileNotFoundError(f"missing per-date files: {missing}")
    records = [json.loads(Path(f).read_text()) for f in sorted(files)]
    kept = union_records(records)
    if not kept:
        raise ValueError("no contingencies in the per-date files; nothing written")
    data = json.loads(case.case_file.read_text())
    full = data["elements"]["contingency"] or {k: {"branch_contingency": k} for k in kept}
    n_total = len(full) if data["elements"]["contingency"] else None
    data["elements"]["contingency"] = {k: full[k] for k in kept}
    for path in (case.screened_file, case.contingency_file):
        move_to_bak(path)
    case.screened_file.parent.mkdir(parents=True, exist_ok=True)
    case.screened_file.write_text(json.dumps(data))
    case.contingency_file.write_text(json.dumps({
        "case": case.name, "emergency_factor": case.recipe.emergency_factor,
        "shadow_price_cap": case.recipe.shadow_price_cap, "source": "uc_day_run screened sets",
        "stress_configs": [r["date"] for r in records], "n_total": n_total, "n_kept": len(kept),
        "contingencies": kept}, indent=2))
    return len(kept)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--dates", nargs="+", required=True)
    a = p.parse_args()
    case = registry.get(a.case)
    files = [case.results_dir / "uc_day" / f"{d}{a.tag}_screened.json" for d in a.dates]
    print(f"{a.case}: {len(files)} per-date files, {merge(case, files)} contingencies kept", flush=True)


if __name__ == "__main__":
    main()
