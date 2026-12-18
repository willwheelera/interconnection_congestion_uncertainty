"""Build a snapshot collection for arbitrary ERCOT hours (case-neutral entry point).

Same recipe as the 8-snapshot pipeline (fetch_load_snapshots, fetch_renewable_snapshots,
build_load_snapshots, build_renewable_availability), whose helpers are reused here, but the
hours come from an argument.  Hours are hour-beginning US/Central clock times (as in the
congestion tables); hour k maps to HourEnding k+1.  Existing 8-snapshot files are untouched.

Output: data/hour_snapshots/<tag>.json, same schema as data/activsg2000_load_collection.json
(plus raw load/renewable CSVs beside it).  Needs an ERCOT token (src/ercot/ercot_auth.py).

Usage:
    uv run python -m src.cases.texas.build_hour_snapshots --tag day0 \
        --hours 2025-07-01T00:00 2025-07-01T01:00 ...
    uv run python -m src.cases.texas.build_hour_snapshots --tag yr --hours-file hours.txt
"""

import argparse
import json
import time

import pandas as pd

from src.paths import REPO_ROOT
from src.ercot.fetch_ercot import build_client
from src.cases.texas.fetch_load_snapshots import ZONE_COLS, LOAD_ENDPOINT
from src.cases.texas.fetch_renewable_snapshots import (
    settled_row, region_values, WIND_ENDPOINT, SOLAR_ENDPOINT,
    WIND_REGIONS, SOLAR_REGIONS)
from src.cases.texas.build_load_snapshots import nominal_zone_load, build_collection
from src.cases.texas.build_renewable_availability import ercot_installed_mw, snapshot_cfs

CASE_FILE = REPO_ROOT / "data" / "activsg2000.json"
OUT_DIR = REPO_ROOT / "data" / "hour_snapshots"


def hours_table(hours: list[str]) -> pd.DataFrame:
    """Rows (timestamp, date, hour_ending 'HH:00') for hour-beginning clock strings."""
    ts = pd.to_datetime(pd.Series(hours), format='ISO8601')
    return pd.DataFrame({
        "timestamp": ts.dt.strftime("%Y-%m-%d %H:%M:%S"),
        "date": ts.dt.strftime("%Y-%m-%d"),
        "hour_ending": (ts.dt.hour + 1).map(lambda h: f"{h:02d}:00")})


def hit_with_retry(client, tries: int = 6, **kw) -> pd.DataFrame:
    """hit_ercot_api with backoff (10, 20, ... s) on HTTP 429."""
    for k in range(tries):
        try:
            return client.hit_ercot_api(verbose=False, **kw)
        except Exception as e:
            if "429" not in str(e) or k == tries - 1:
                raise
            time.sleep(min(60, 10 * (k + 1)))


def by_date(frame: pd.DataFrame, col: str) -> dict:
    """Split a range response into {YYYY-MM-DD: frame} on the date column `col`."""
    key = pd.to_datetime(frame[col]).dt.strftime("%Y-%m-%d")
    return {d: g for d, g in frame.groupby(key)}


def fetch_loads(client, hrs: pd.DataFrame) -> pd.DataFrame:
    """Zonal actual load (MW) per hour; one range request over the hours' dates."""
    lo, hi = hrs["date"].min(), hrs["date"].max()
    days = by_date(hit_with_retry(client, endpoint=LOAD_ENDPOINT,
                                  operatingDayFrom=lo, operatingDayTo=hi), "OperatingDay")
    rows = []
    for _, h in hrs.iterrows():
        m = days.get(h["date"])
        m = None if m is None else m[m["HourEnding"] == h["hour_ending"]]
        if m is None or m.empty:
            continue
        m = m.iloc[0]
        rows.append({**h, "max_price": float("nan"), "max_constraint": "",
                     **{c: float(m[c]) for c in ZONE_COLS}})
    return pd.DataFrame(rows, columns=None if rows else hrs.columns)


def fetch_renewables(client, hrs: pd.DataFrame) -> pd.DataFrame:
    """Wind and solar regional GEN and COP HSL per hour; one range request per fuel."""
    fuels = (("wind", WIND_ENDPOINT, WIND_REGIONS), ("solar", SOLAR_ENDPOINT, SOLAR_REGIONS))
    lo, hi = hrs["date"].min(), hrs["date"].max()
    days = {}
    for f, ep, _ in fuels:
        got = hit_with_retry(client, endpoint=ep, deliveryDateFrom=lo, deliveryDateTo=hi)
        days.update({(f, d): g for d, g in by_date(got, "DeliveryDate").items()})
    rows = []
    for _, h in hrs.iterrows():
        row, he = dict(h), int(h["hour_ending"].split(":")[0])
        for fuel, _, regions in fuels:
            day = days.get((fuel, h["date"]))
            if day is None:
                break
            sub = day[(day["HourEnding"] == he) & day["GenSystemWide"].notna()]
            if sub.empty:
                break
            row.update(region_values(settled_row(day, he), fuel, regions))
        else:
            rows.append(row)
    return pd.DataFrame(rows, columns=None if rows else hrs.columns)


def common_hours(hrs: pd.DataFrame, loads: pd.DataFrame, ren: pd.DataFrame):
    """(loads, ren, skipped timestamps): keep only hours present in both datasets.

    A day or hour missing from either source (a DST gap, an unpublished day) drops that
    hour from both, so the two tables stay aligned; the dropped timestamps are returned."""
    keep = set(loads["timestamp"]) & set(ren["timestamp"])
    skipped = [t for t in hrs["timestamp"] if t not in keep]
    return (loads[loads["timestamp"].isin(keep)].reset_index(drop=True),
            ren[ren["timestamp"].isin(keep)].reset_index(drop=True), skipped)


def build_hour_collection(loads: pd.DataFrame, renewables: pd.DataFrame) -> dict:
    """Collection dict (nominal zone MW, installed MW, snapshots with zone scales and cf)."""
    nominal = nominal_zone_load(CASE_FILE)
    installed = ercot_installed_mw()
    snaps = build_collection(nominal, loads)
    cfs = snapshot_cfs(renewables, installed)
    for s in snaps:
        s["renewable_cf"] = cfs[s["timestamp"]]
    return {"nominal_zone_mw": nominal, "snapshots": snaps, "ercot_installed_mw": installed}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--hours", nargs="+")
    g.add_argument("--hours-file", help="text file, one hour-beginning timestamp per line")
    a = p.parse_args()
    hours = a.hours or open(a.hours_file).read().split("\n")
    hrs = hours_table([h for h in hours if h.strip()])
    if (OUT_DIR / f"{a.tag}.json").exists():
        print(f"{a.tag} already saved; skipping")
        return
    t0 = time.time()
    client = build_client()
    loads, ren, skipped = common_hours(hrs, fetch_loads(client, hrs),
                                       fetch_renewables(client, hrs))
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / f"{a.tag}_skipped.json").write_text(json.dumps(skipped))
    print(f"{a.tag}: skipped {len(skipped)} hours missing in a dataset: {skipped}")
    loads.to_csv(OUT_DIR / f"{a.tag}_load.csv", index=False)
    ren.to_csv(OUT_DIR / f"{a.tag}_renewable.csv", index=False)
    coll = build_hour_collection(loads, ren)
    (OUT_DIR / f"{a.tag}.json").write_text(json.dumps(coll, indent=2))
    print(f"{a.tag}: {len(coll['snapshots'])} snapshots in {time.time() - t0:.0f} s -> {OUT_DIR / (a.tag + '.json')}")


if __name__ == "__main__":
    main()
