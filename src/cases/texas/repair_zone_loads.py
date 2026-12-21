"""Repair false zone-load dips in np6-345 hourly snapshots using post-settlement loads.

Detection: for each zone, ratio = np6 load / post-settlement load per hour; a bad hour has
ratio below DIP_RATIO times the zone's centered 15-day rolling median ratio (the two sources
define zones slightly differently, so a constant offset is removed) and np6 lies more than
MIN_GAP_MW below that offset-corrected post-settlement value.
Repair: bad zone values (and Total) are replaced by the post-settlement values; the
collection is rebuilt with build_hour_collection.  Originals are kept as <name>.orig.

Usage: uv run python -m src.cases.texas.repair_zone_loads [--dry-run]
"""

import argparse
import glob
import json
import shutil
from pathlib import Path

import pandas as pd

from src.cases.texas.build_hour_snapshots import OUT_DIR, build_hour_collection

POST_FILE = OUT_DIR / "post_settlement_2025.csv"
ZONE_MAP = {"Coast": "coast", "East": "east", "FarWest": "far_west", "North": "north",
            "NorthC": "north_central", "Southern": "southern", "SouthC": "south_central",
            "West": "west"}
DIP_RATIO = 0.7
MIN_GAP_MW = 100.0
WINDOW_H = 24 * 15


def to_utc_index(local_ts: pd.Series) -> pd.DatetimeIndex:
    """Naive US/Central hour-beginning strings -> UTC (ambiguous/missing DST hours -> NaT)."""
    ts = pd.to_datetime(local_ts).dt.tz_localize("America/Chicago", ambiguous="NaT",
                                                 nonexistent="NaT")
    return pd.DatetimeIndex(ts.dt.tz_convert("UTC"))


def dip_mask(np6: pd.Series, post: pd.Series) -> pd.Series:
    """Boolean per hour (aligned index): np6 far below post-settlement after offset removal."""
    ratio = np6 / post
    offset = ratio.rolling(WINDOW_H, center=True, min_periods=100).median()
    return (ratio < DIP_RATIO * offset) & (offset * post - np6 > MIN_GAP_MW)


def repair_loads(loads: pd.DataFrame, post: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(repaired copy of loads, table of repaired (timestamp, zone, np6, post) entries).

    loads: np6 table with 'timestamp' and zone columns (MW); post: post-settlement table
    indexed by UTC hour-beginning with columns ZONE_MAP values and 'system_total'."""
    out, rows = loads.copy(), []
    idx = to_utc_index(loads["timestamp"])
    ok = ~idx.isna()
    for z, g in ZONE_MAP.items():
        l = loads[ok].set_index(idx[ok])[z]
        common = l.index.intersection(post.index)
        bad = dip_mask(l[common], post.loc[common, g])
        for t in common[bad]:
            row = loads.index[ok][list(idx[ok]).index(t)]
            rows.append((loads.at[row, "timestamp"], z, loads.at[row, z], post.at[t, g]))
            out.at[row, z] = post.at[t, g]
            out.at[row, "Total"] = post.at[t, "system_total"]
    return out, pd.DataFrame(rows, columns=["timestamp", "zone", "np6", "post"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    post = pd.read_csv(POST_FILE)
    post = post.set_index(pd.to_datetime(post["interval_start_utc"]))
    files = sorted(glob.glob(str(OUT_DIR / "2025_??_load.csv")))
    loads = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    fixed, log = repair_loads(loads, post)
    log.to_csv(OUT_DIR / "repaired_zone_loads.csv", index=False)
    months = sorted(set(log["timestamp"].str[:7]))
    print(f"{len(log)} zone-hour entries, {log['timestamp'].nunique()} hours, months {months}")
    print(log.groupby("zone").size().to_dict())
    if a.dry_run:
        return
    for m in months:
        tag = m.replace("-", "_")
        sub = fixed[fixed["timestamp"].str.startswith(m)].reset_index(drop=True)
        sub["max_constraint"] = sub["max_constraint"].fillna("")
        ren = pd.read_csv(OUT_DIR / f"{tag}_renewable.csv")
        ren = ren[ren["timestamp"].isin(sub["timestamp"])].reset_index(drop=True)
        for name in (f"{tag}_load.csv", f"{tag}.json"):
            if not (OUT_DIR / (name + ".orig")).exists():
                shutil.copy(OUT_DIR / name, OUT_DIR / (name + ".orig"))
        sub.to_csv(OUT_DIR / f"{tag}_load.csv", index=False)
        coll = build_hour_collection(sub, ren)
        (OUT_DIR / f"{tag}.json").write_text(json.dumps(coll, indent=2))


if __name__ == "__main__":
    main()
