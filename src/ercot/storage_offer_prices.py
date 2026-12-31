"""Battery SCED energy offer curves from the ERCOT 60-day disclosure (public, no login)."""
import sys
import numpy as np
import pandas as pd
import gridstatus

OUT_DIR = "data/ercot"
DAYS = ["2025-02-20", "2025-03-06", "2025-05-12", "2025-08-18", "2025-10-27", "2025-12-17"]
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
STORAGE_TYPE = "PWRSTR"


def fetch_day(day):
    """Raw disclosure tables for one day: dict of DataFrames."""
    return gridstatus.Ercot().get_60_day_sced_disclosure(pd.Timestamp(day), process=False)


def to_curves(df, name_col, time_col, mw_prefix, price_prefix, side):
    """Wide cumulative-MW/price columns -> long table (resource, time, side, point, mw_cum, price)."""
    mw_cols = [c for c in df.columns if c.startswith(mw_prefix)]
    pr_cols = [c for c in df.columns if c.startswith(price_prefix)]
    key = df[[name_col, time_col]].rename(columns={name_col: "resource", time_col: "time"})
    key["side"] = side
    n = len(mw_cols)
    mw = df[mw_cols].to_numpy(float)
    pr = df[pr_cols].to_numpy(float)
    idx = np.repeat(np.arange(len(df)), n)
    out = key.iloc[idx].reset_index(drop=True)
    out["point"] = np.tile(np.arange(1, n + 1), len(df))
    out["mw_cum"] = mw.ravel()
    out["price"] = pr.ravel()
    return out[out["mw_cum"].notna() & out["price"].notna()]


def storage_curves(tables):
    """Long offer-curve table for battery gen side ('discharge') and matched load side ('charge')."""
    g, l = tables["sced_gen_resource"], tables["sced_load_resource"]
    g = g[g["Resource Type"] == STORAGE_TYPE]
    gen = to_curves(g, "Resource Name", "SCED Timestamp", "SCED1 Curve-MW", "SCED1 Curve-Price", "discharge")
    prefixes = set(g["Resource Name"].str.split("_").str[0])
    l = l[l["Resource Name"].str.split("_").str[0].isin(prefixes)]
    load = to_curves(l, "Resource Name", "SCED Timestamp", "SCED Bid to Buy Curve-MW", "SCED Bid to Buy Curve-Price", "charge")
    return pd.concat([gen, load], ignore_index=True)


def curve_stats(curves):
    """Per resource-interval-side: offered MW, lowest price, price at 50% of offered MW. Idle (0 MW) dropped."""
    c = curves.sort_values(["side", "resource", "time", "point"]).copy()
    keys = ["side", "resource", "time"]
    c["total"] = c.groupby(keys)["mw_cum"].transform("max")
    c = c[c["total"] > 0]
    c = c[c["mw_cum"] > c.groupby(keys)["mw_cum"].shift(fill_value=0)]
    low = c.groupby(keys).agg(total_mw=("total", "first"), low_price=("price", "min"))
    half = c[c["mw_cum"] >= 0.5 * c["total"]].groupby(keys)["price"].first().rename("price_at_50pct")
    return low.join(half).reset_index()


def weighted_quantiles(x, w, qs):
    """MW-weighted quantiles of x (n,) with weights w (n,)."""
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return np.array([x[o][np.searchsorted(cw, q)] for q in qs])


def summarize(stats):
    """Print counts and MW-weighted quantiles of low_price and price_at_50pct per side."""
    for side, s in stats.groupby("side"):
        print(f"{side}: {s['resource'].nunique()} resources, {len(s)} resource-intervals")
        for col in ["low_price", "price_at_50pct"]:
            q = weighted_quantiles(s[col].to_numpy(float), s["total_mw"].to_numpy(float), QUANTILES)
            print(f"  {col} q10/25/50/75/90 =", np.round(q, 2))
            print(f"    share at cap>=4500: {np.average(s[col] >= 4500, weights=s['total_mw']):.2f}, share <=0: {np.average(s[col] <= 0, weights=s['total_mw']):.2f}")


def low_price_report(stats):
    """Print MW-weighted share of discharge lowest offers below $0/15/30 (overall, per day) and q01/q05/q10."""
    s = stats[stats["side"] == "discharge"]
    x, w = s["low_price"].to_numpy(float), s["total_mw"].to_numpy(float)
    print("discharge lowest offer, share below 0/15/30:", [round(np.average(x < t, weights=w), 3) for t in (0, 15, 30)])
    print("  q01/q05/q10:", np.round(weighted_quantiles(x, w, [0.01, 0.05, 0.1]), 2))
    for day, d in s.groupby("day"):
        dx, dw = d["low_price"].to_numpy(float), d["total_mw"].to_numpy(float)
        print(f"  {day}: share below 0/15/30 =", [round(np.average(dx < t, weights=dw), 3) for t in (0, 15, 30)])


def main(days):
    all_stats = []
    for day in days:
        try:
            curves = storage_curves(fetch_day(day))
        except Exception as e:
            print(f"skip {day}: {type(e).__name__} {str(e)[:100]}")
            continue
        curves.to_parquet(f"{OUT_DIR}/storage_offer_curves_{day}.parquet")
        st = curve_stats(curves)
        st["day"] = day
        all_stats.append(st)
        print(f"{day}: {len(curves)} curve points saved")
    stats = pd.concat(all_stats, ignore_index=True)
    stats.to_parquet(f"{OUT_DIR}/storage_offer_stats.parquet")
    summarize(stats)
    low_price_report(stats)


if __name__ == "__main__":
    if sys.argv[1:] == ["--summary-only"]:
        stats = pd.read_parquet(f"{OUT_DIR}/storage_offer_stats.parquet")
        summarize(stats)
        low_price_report(stats)
    else:
        main(sys.argv[1:] or DAYS)
