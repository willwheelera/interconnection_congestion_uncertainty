"""Why did ERCOT price spike with cheap thermal MW undispatched? Per-interval lambda and cheap unused capacity at the spike hours.

Lambda: raw 5-min NP6-322-CD rows (data/ercot/system_lambda_raw). Capacity: SCED 60-day disclosure thermal rows with all columns
(data/ercot/sced_thermal_full/<date>.parquet, fetched on first use; the disclosure has one SCED snapshot per 15 min).
Cheap unused MW of online thermal resources, counting only MW offered <= PRICE:
  to_hsl = sum over units of max(min(offered, HSL) - BP, 0); to_hasl, to_hdl = same with HASL, HDL (HDL is the ramp-limited
  SCED high dispatch limit); net_to_hsl = sum of (min(offered, HSL) - BP) without clipping, as offer_stack_compare (units with BP above
  their cheap MW offset others). The disclosure has no ramp-rate column.

Writes results/<case>/uc_day/winter_check/spike_limits_hourly.csv and spike_limits_interval.csv.
Usage:  source gridstatus_api_key.sh && uv run python -m src.ercot.spike_hour_limits [--case texas2k_series25]
"""
import argparse

import numpy as np
import pandas as pd

from src.cases.registry import get_case
from src.ercot.data_paths import ERCOT_DATA
from src.ercot.thermal_offer_costs import FUEL_GROUP
from src.sweeps.offer_stack_compare import mw_below_price

PRICE = 100.0
SPIKE = 100.0
FULL_DIR = ERCOT_DATA / "sced_thermal_full"


def headroom(offered: np.ndarray, base: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """Cheap unused MW per resource (n,): max(min(offered, cap) - base, 0). offered = MW offered at <= price, base = Base Point, cap = limit (n,)."""
    return np.maximum(np.minimum(offered, cap) - base, 0.0)


def full_day(day: str) -> pd.DataFrame:
    """Thermal SCED disclosure rows of one day with all columns (cached parquet; fetched from ERCOT if missing)."""
    f = FULL_DIR / f"{day}.parquet"
    if not f.exists():
        import gridstatus
        g = gridstatus.Ercot().get_60_day_sced_disclosure(pd.Timestamp(day), process=False)["sced_gen_resource"]
        FULL_DIR.mkdir(parents=True, exist_ok=True)
        g[g["Resource Type"].isin(FUEL_GROUP)].to_parquet(f)
    return pd.read_parquet(f)


def resource_headroom(day: str) -> pd.DataFrame:
    """Per online thermal resource and SCED snapshot of one day: cheap unused MW (offered <= PRICE) to HSL, HASL and HDL (clipped at 0),
    net_hsl = min(offered, HSL) - Base Point (not clipped, as in offer_stack_compare), and HSL - HASL."""
    g = full_day(day)
    g = g[g["Telemetered Resource Status"].fillna("").str.startswith("ON") & (g["HSL"] > 0) & g["SCED1 Curve-MW1"].notna()]
    n = len([c for c in g.columns if c.startswith("SCED1 Curve-MW")])
    mw = g[[f"SCED1 Curve-MW{i}" for i in range(1, n + 1)]].to_numpy(float)
    pr = g[[f"SCED1 Curve-Price{i}" for i in range(1, n + 1)]].to_numpy(float)
    hsl, hasl, hdl, bp = (g[c].to_numpy(float) for c in ("HSL", "HASL", "HDL", "Base Point"))
    off = mw_below_price(mw, pr, np.full(len(g), np.inf), np.array([PRICE]))[:, 0]
    return pd.DataFrame({"sced_time": pd.DatetimeIndex(g["SCED Timestamp"]).tz_convert("US/Central").tz_localize(None),
                         "resource": g["Resource Name"].to_numpy(), "rtype": g["Resource Type"].to_numpy(),
                         "mw_to_hsl": headroom(off, bp, hsl), "mw_to_hasl": headroom(off, bp, hasl), "mw_to_hdl": headroom(off, bp, hdl),
                         "net_to_hsl": np.minimum(off, hsl) - bp, "hsl_minus_hasl": hsl - hasl, "online_hsl": hsl})


def interval_capacity(day: str) -> pd.DataFrame:
    """Per SCED snapshot of one day: sums over online thermal resources of the resource_headroom columns (MW)."""
    r = resource_headroom(day)
    return r.drop(columns=["resource", "rtype"]).groupby("sced_time").sum().reset_index()


def persistence(r: pd.DataFrame, hour: int, k: int) -> pd.Series:
    """Unused-to-HSL MW in hour `hour` (mean over snapshots) held by resources with headroom > 0 in every snapshot of hours hour-k..hour+k.
    r: resource_headroom output. Returns share and the top 5 resources (name:MW) as a Series (share, top5)."""
    h = r["sced_time"].dt.hour
    w = r[(h >= hour - k) & (h <= hour + k)]
    on = w[h[w.index] == hour]
    always = (w.groupby("resource")["mw_to_hsl"].min() > 0)
    per = on.groupby("resource")["mw_to_hsl"].sum() / on["sced_time"].nunique()
    held = per[per.index.isin(always.index[always])]
    top = per.nlargest(5)
    rt = r.drop_duplicates("resource").set_index("resource")["rtype"]
    return pd.Series({"persist_share": held.sum() / per.sum(),
                      "top5": "; ".join(f"{i}({rt[i]}):{v:.0f}" for i, v in top.items())})


def interval_lambda(day: str) -> pd.DataFrame:
    """Raw SCED lambda rows of a day: columns sced_time (naive US/Central), lam."""
    r = pd.read_parquet(ERCOT_DATA / "system_lambda_raw" / f"{day}.parquet")
    return pd.DataFrame({"sced_time": pd.to_datetime(r["SCEDTimestamp"]), "lam": r["CappedSystemLambda"].astype(float)}).sort_values("sced_time")


def lambda_hour_stats(lam: pd.DataFrame) -> pd.DataFrame:
    """Per clock hour from lam (sced_time, lam): n runs, n runs > SPIKE, max, hourly mean, share of the mean from the top 2 runs."""
    h = lam.groupby(lam["sced_time"].dt.floor("h"))["lam"]
    top2 = h.apply(lambda x: x.nlargest(2).sum())
    out = pd.DataFrame({"n_runs": h.size(), "n_gt100": h.apply(lambda x: (x > SPIKE).sum()), "max_lam": h.max(), "lam_mean": h.mean(),
                        "top2_share": top2 / h.sum()})
    return out.rename_axis("hour_start").reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="texas2k_series25")
    a = ap.parse_args()
    d = get_case(a.case).results_dir / "uc_day" / "winter_check"
    sp = pd.read_csv(d / "spike_hours.csv")
    hrs, ints = [], []
    for day, g in sp.groupby("date"):
        lam, cap = interval_lambda(day), interval_capacity(day)
        cap["hour"] = cap["sced_time"].dt.hour
        li = pd.merge_asof(cap.sort_values("sced_time"), lam, on="sced_time", direction="nearest", tolerance=pd.Timedelta("3min"))
        li = li[li["hour"].isin(g["hour"])]
        li.insert(0, "date", day)
        ints.append(li)
        ls = lambda_hour_stats(lam)
        ls["hour"] = ls["hour_start"].dt.hour
        ch = cap.groupby("hour").mean(numeric_only=True).add_prefix("mean_").reset_index().rename(columns={"mean_hour": "hour"})
        h = g[["date", "hour", "system_lambda"]].merge(ls.drop(columns="hour_start"), on="hour").merge(ch, on="hour")
        r = resource_headroom(day)
        pe = pd.DataFrame([persistence(r, hh, 0).rename(hh) for hh in g["hour"]]).reset_index(names="hour")
        pe3 = pd.DataFrame([persistence(r, hh, 1).rename(hh) for hh in g["hour"]]).reset_index(names="hour")[["hour", "persist_share"]]
        h = h.merge(pe, on="hour").merge(pe3.rename(columns={"persist_share": "persist_share_3h"}), on="hour")
        hrs.append(h)
    pd.concat(hrs).to_csv(d / "spike_limits_hourly.csv", index=False)
    pd.concat(ints).to_csv(d / "spike_limits_interval.csv", index=False)
    top = pd.concat(hrs).nlargest(5, "system_lambda")
    cols = ["date", "hour", "lam_mean", "n_runs", "n_gt100", "max_lam", "top2_share", "mean_mw_to_hsl", "mean_net_to_hsl", "mean_mw_to_hasl", "mean_mw_to_hdl", "persist_share", "persist_share_3h"]
    print(top[cols].round(2).to_string(index=False))
    print(top[["date", "hour", "top5"]].to_string(index=False))


if __name__ == "__main__":
    main()
