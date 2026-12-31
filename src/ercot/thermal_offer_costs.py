"""Thermal generator offer statistics from the ERCOT 60-day SCED disclosure (public, no login).

Per day and thermal resource: type, fuel group, HSL/LSL, median SCED energy offer price at
25/50/75/100% of HSL, start-up offers per MW (hot, intermediate, cold) and Min Gen Cost.
Writes data/ercot/thermal_offer_stats.parquet; raw thermal rows are cached in data/ercot/sced_thermal/.

Usage:  uv run python -m src.ercot.thermal_offer_costs [YYYY-MM-DD ...]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import gridstatus

OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "ercot"
DAYS = ["2025-01-15", "2025-02-19", "2025-03-19", "2025-04-16", "2025-05-14", "2025-06-18",
        "2025-07-16", "2025-08-20", "2025-09-17", "2025-10-15", "2025-11-19", "2025-12-17"]
FUEL_GROUP = {"CCGT90": "gas", "CCLE90": "gas", "SCGT90": "gas", "SCLE90": "gas", "GSREH": "gas",
              "GSNONR": "gas", "GSSUP": "gas", "CLLIG": "coal", "NUC": "nuclear", "DSL": "dfo"}
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
OFFER_CAP = 5000.0   # ERCOT system-wide offer cap ($/MWh)


def thermal_day(day: str) -> pd.DataFrame:
    """SCED generation-resource rows of thermal resource types for one day (cached parquet)."""
    f = OUT_DIR / "sced_thermal" / f"{day}.parquet"
    if not f.exists():
        g = gridstatus.Ercot().get_60_day_sced_disclosure(pd.Timestamp(day), process=False)["sced_gen_resource"]
        g = g[g["Resource Type"].isin(FUEL_GROUP)]
        keep = [c for c in g.columns if c.startswith("SCED1 Curve") or c in
                ("Resource Name", "Resource Type", "HSL", "LSL", "Telemetered Resource Status", "Start Up Cold Offer",
                 "Start Up Hot Offer", "Start Up Inter Offer", "Min Gen Cost")]
        g[keep].to_parquet(f)
    return pd.read_parquet(f)


def price_at_mw(mw: np.ndarray, pr: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Offer price at cumulative MW x (n,) from curves mw, pr (n, k; NaN-padded): price of the first point with mw >= x, else the last."""
    ok = mw >= x[:, None]
    last = (~np.isnan(mw)).sum(1) - 1
    idx = np.where(ok.any(1), ok.argmax(1), last)
    return pr[np.arange(len(x)), idx]


def interval_prices(g: pd.DataFrame) -> pd.DataFrame:
    """Per SCED interval: offer price at each FRACTIONS of HSL (above LSL, clipped to [0, OFFER_CAP]). g needs HSL, LSL, curve columns."""
    n = (len([c for c in g.columns if c.startswith("SCED1 Curve-MW")]))
    mw = g[[f"SCED1 Curve-MW{i}" for i in range(1, n + 1)]].to_numpy(float)
    pr = g[[f"SCED1 Curve-Price{i}" for i in range(1, n + 1)]].to_numpy(float)
    hsl, lsl = g["HSL"].to_numpy(float), g["LSL"].to_numpy(float)
    cols = {f"p{int(100 * f)}": np.clip(price_at_mw(mw, pr, np.maximum(f * hsl, lsl + 0.01)), 0.0, OFFER_CAP)
            for f in FRACTIONS}
    return pd.DataFrame(cols, index=g.index)


def resource_stats(g: pd.DataFrame, day: str) -> pd.DataFrame:
    """Per-resource medians over the day's intervals (resources not out of service, HSL > 0, curve present)."""
    g = g[(g["HSL"] > 0) & (g["Telemetered Resource Status"] != "OUT") & g["SCED1 Curve-MW1"].notna()].copy()
    g = g.join(interval_prices(g))
    g["start_hot"], g["start_inter"], g["start_cold"] = g["Start Up Hot Offer"], g["Start Up Inter Offer"], g["Start Up Cold Offer"]
    cols = ["HSL", "LSL", "p25", "p50", "p75", "p100", "start_hot", "start_inter", "start_cold", "Min Gen Cost"]
    s = g.groupby(["Resource Name", "Resource Type"])[cols].median().reset_index()
    s = s.rename(columns={"Resource Name": "resource", "Resource Type": "rtype", "HSL": "hsl", "LSL": "lsl",
                          "Min Gen Cost": "min_gen_cost"})
    s["fuel"] = s["rtype"].map(FUEL_GROUP)
    for k in ("hot", "inter", "cold"):
        s[f"start_{k}_per_mw"] = s[f"start_{k}"] / s["hsl"]
    s.insert(0, "day", day)
    return s


def main(days):
    out, t0 = [], time.time()
    for i, day in enumerate(days):
        out.append(resource_stats(thermal_day(day), day))
        print(f"{day}: {len(out[-1])} resources, elapsed {time.time() - t0:.0f}s", flush=True)
    stats = pd.concat(out, ignore_index=True)
    stats.to_parquet(OUT_DIR / "thermal_offer_stats.parquet")
    print(stats.groupby("fuel")[["hsl", "p75", "start_hot_per_mw", "start_cold_per_mw", "min_gen_cost"]].median().round(2))


if __name__ == "__main__":
    main(sys.argv[1:] or DAYS)
