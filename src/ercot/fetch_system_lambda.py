"""Fetch ERCOT SCED system lambda (NP6-322-CD) for given days and average it to hourly values.

Needs the cached token (src/ercot/ercot_auth.py) and ERCOT_PUBLIC_API_SUBSCRIPTION_KEY in the environment.
Raw 5-min rows: data/ercot/system_lambda_raw/<date>.parquet.  Hourly mean by hour-beginning US/Central clock
time (same convention as rtm_spp_hubavg_2025.parquet): data/ercot/system_lambda_hourly.parquet (hour, system_lambda).

The real-time ORDC price adder report (NP6-323-CD) is not in the API's public endpoint map, so it is not fetched.

Usage:  uv run python -m src.ercot.fetch_system_lambda [--dates 2025-08-20 ...]   (default: dates of summary_12day.csv)
"""
import argparse
import time

import pandas as pd

from src.cases.registry import get_case
from src.ercot.data_paths import ERCOT_DATA
from src.ercot.fetch_ercot import build_client, date_filters, window

ENDPOINT = "/np6-322-cd/sced_system_lambda"
RAW_DIR = ERCOT_DATA / "system_lambda_raw"
HOURLY = ERCOT_DATA / "system_lambda_hourly.parquet"


def hourly_mean(raw: pd.DataFrame) -> pd.DataFrame:
    """Mean SystemLambda of the SCED runs in each clock hour (hour-beginning, US/Central, naive).

    raw: columns SCEDTimestamp (US/Central, string or datetime) and CappedSystemLambda.  Returns columns hour, system_lambda."""
    t = pd.to_datetime(raw["SCEDTimestamp"])
    s = raw["CappedSystemLambda"].astype(float).groupby(t.dt.floor("h")).mean()
    return s.rename("system_lambda").rename_axis("hour").reset_index()


def fetch_day(client, date: str) -> pd.DataFrame:
    """Raw 5-min system lambda rows of one US/Central calendar day."""
    start, end = window(date, "day")
    params = date_filters("sced", start, end)
    return client.hit_ercot_api(endpoint=ENDPOINT, verbose=False, **params)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dates", nargs="*")
    p.add_argument("--case", default="texas2k_series25")
    a = p.parse_args()
    dates = a.dates or pd.read_csv(get_case(a.case).results_dir / "uc_day" / "summary_12day.csv").date.tolist()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    client = build_client()
    t0, parts = time.time(), []
    for d in dates:
        f = RAW_DIR / f"{d}.parquet"
        if not f.exists():
            fetch_day(client, d).to_parquet(f)
        raw = pd.read_parquet(f)
        parts.append(hourly_mean(raw))
        print(f"{d}: {len(raw)} rows, {time.time() - t0:.0f}s", flush=True)
    pd.concat(parts).to_parquet(HOURLY)


if __name__ == "__main__":
    main()
