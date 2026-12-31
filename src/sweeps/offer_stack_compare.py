"""Thermal MW offered at or below given prices, ERCOT SCED offers vs the model's committed units, at the spike hours.

Model: per-unit commitment and cost curves of a uc_day_run with --tag _U (<date>_U_unit_commit.csv, <date>_U_unit_curves.json).
Segment price = slope of the piecewise cost; output up to p_min counts as offered at any price.
ERCOT: sced_thermal offer curves of online thermal resources, cumulative offered MW capped at HSL, averaged over the hour's intervals.

Writes results/<case>/uc_day/winter_check/offer_stack.csv (date, hour, system_lambda, source, price, mw);
source = ercot / model for MW offered <= price, and ercot_hsl, ercot_out, model_pmax, model_out (price NaN) for totals.

Usage:  uv run python -m src.sweeps.offer_stack_compare [--case texas2k_series25]
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.ercot.thermal_offer_costs import FUEL_GROUP, thermal_day
from src.paths import REPO_ROOT
from src.sweeps.uc_day_supply_compare import model_day  # noqa: F401  (hour convention shared with uc_winter_gap_check)

PRICES = np.array([25, 50, 100, 250, 500, 1000, 5000], float)
THERMAL = ("ng", "coal", "nuclear", "dfo")
N_SEG = 4   # model curves: 25/50/75/100% of p_max


def mw_below_price(mw: np.ndarray, pr: np.ndarray, cap: np.ndarray, prices: np.ndarray) -> np.ndarray:
    """MW offered at price <= each of `prices` (m,). mw, pr (n, k): cumulative offer MW and price per point (NaN padded);
    cap (n,): MW limit (HSL). Returns (n, m): the largest cumulative MW of a point with price <= p, capped at cap
    (offers are assumed non-decreasing in price, so a later cheaper point does not extend the stack)."""
    okp = np.nan_to_num(pr, nan=np.inf)[:, :, None] <= prices[None, None, :]
    m = np.where(okp, np.nan_to_num(mw, nan=0.0)[:, :, None], 0.0).max(axis=1)
    return np.minimum(m, cap[:, None])


def segment_table(p_min: np.ndarray, p_max: np.ndarray, x: np.ndarray, cost: np.ndarray):
    """Cumulative MW and price of the cost segments of units (n,) with breakpoints x (n, k+1) and cost (n, k+1) (x[:, 0] = p_min):
    mw (n, k+1) with mw[:, 0] = p_min at price -inf and mw[:, j] = x[:, j]; price (n, k+1) = slope of segment j."""
    dx = np.diff(x, axis=1)
    slope = np.where(dx > 1e-9, np.diff(cost, axis=1) / np.where(dx > 1e-9, dx, 1.0), -np.inf)
    price = np.concatenate([np.full((len(x), 1), -np.inf), slope], axis=1)
    mw = np.concatenate([x[:, :1], x[:, 1:]], axis=1)
    return np.minimum(mw, p_max[:, None]), price


def unit_breakpoints(info: dict) -> tuple[list, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(keys, p_min, p_max, x, cost) with x, cost (n, 5) the cost curve at p_min and 25/50/75/100% of p_max (clipped to >= p_min).
    Piecewise curves are interpolated; polynomial curves (keys '0'..'2') evaluated."""
    keys = list(info)
    pmin = np.array([info[k]["p_min"] for k in keys])
    pmax = np.array([info[k]["p_max"] for k in keys])
    x = np.maximum(pmax[:, None] * np.linspace(0, 1, N_SEG + 1)[None, :], pmin[:, None])
    x[:, 0] = pmin
    cost = np.empty_like(x)
    for i, k in enumerate(keys):
        v = info[k]["p_cost"]
        if isinstance(v, dict):
            cost[i] = sum(float(c) * x[i] ** int(e) for e, c in v.items())
        else:
            a = np.array(v, float)
            cost[i] = np.interp(x[i], a[:, 0], a[:, 1])
    return keys, pmin, pmax, x, cost


def model_stack(date: str, tag: str, hours: list[int], d) -> pd.DataFrame:
    """Rows (hour, source, price, mw) for the model's committed thermal units in `hours` (EGRET period = hour + 1)."""
    info = {k: v for k, v in json.loads((d / f"{date}{tag}_unit_curves.json").read_text()).items() if v["fuel"] in THERMAL}
    keys, pmin, pmax, x, cost = unit_breakpoints(info)
    mw, pr = segment_table(pmin, pmax, x, cost)
    below = mw_below_price(mw, pr, pmax, PRICES)
    uc = pd.read_csv(d / f"{date}{tag}_unit_commit.csv", dtype={"g": str})
    uc = uc[uc.g.isin(info)]
    on = uc.pivot(index="g", columns="t", values="on").reindex(keys).fillna(0.0)
    pg = uc.pivot(index="g", columns="t", values="pg_mw").reindex(keys).fillna(0.0)
    rows = []
    for h in hours:
        o = on[h + 1].to_numpy() > 0.5
        for p, v in zip(PRICES, below[o].sum(0)):
            rows.append((h, "model", p, v))
        rows += [(h, "model_pmax", np.nan, pmax[o].sum()), (h, "model_out", np.nan, pg[h + 1].to_numpy().sum())]
    return pd.DataFrame(rows, columns=["hour", "source", "price", "mw"])


def ercot_stack(date: str, hours: list[int]) -> pd.DataFrame:
    """Rows (hour, source, price, mw) for ERCOT online thermal resources: mean over the hour's SCED intervals of the sums."""
    t = thermal_day(date)
    s = pd.read_parquet(REPO_ROOT / "data" / "ercot" / "sced_supply" / f"{date}.parquet")
    s = s[s["Resource Type"].isin(FUEL_GROUP)]
    assert (t["Resource Name"].to_numpy() == s["Resource Name"].to_numpy()).all()
    ok = s["Telemetered Resource Status"].fillna("").str.startswith("ON").to_numpy() & (t["HSL"].to_numpy() > 0) & t["SCED1 Curve-MW1"].notna().to_numpy()
    t, s = t[ok], s[ok]
    n = len([c for c in t.columns if c.startswith("SCED1 Curve-MW")])
    mw = t[[f"SCED1 Curve-MW{i}" for i in range(1, n + 1)]].to_numpy(float)
    pr = t[[f"SCED1 Curve-Price{i}" for i in range(1, n + 1)]].to_numpy(float)
    hsl = t["HSL"].to_numpy(float)
    below = mw_below_price(mw, pr, hsl, PRICES)
    cols = {f"p{int(p)}": below[:, j] for j, p in enumerate(PRICES)}
    df = pd.DataFrame({"hour": pd.DatetimeIndex(s["Interval Start"]).hour, "interval": s["Interval Start"].to_numpy(),
                       "hsl": hsl, "out": s["Base Point"].to_numpy(float), **cols})
    per_int = df.groupby(["hour", "interval"]).sum(numeric_only=True)
    avg = per_int.groupby("hour").mean().reindex(hours)
    rows = [(h, "ercot", p, avg.loc[h, f"p{int(p)}"]) for h in hours for p in PRICES]
    rows += [(h, "ercot_hsl", np.nan, avg.loc[h, "hsl"]) for h in hours] + [(h, "ercot_out", np.nan, avg.loc[h, "out"]) for h in hours]
    return pd.DataFrame(rows, columns=["hour", "source", "price", "mw"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="texas2k_series25")
    ap.add_argument("--tag", default="_U")
    a = ap.parse_args()
    d = REPO_ROOT / "results" / a.case / "uc_day"
    sp = pd.read_csv(d / "winter_check" / "spike_hours.csv")
    parts = []
    for date, g in sp.groupby("date"):
        hours = sorted(g["hour"].astype(int))
        df = pd.concat([ercot_stack(date, hours), model_stack(date, a.tag, hours, d)])
        df.insert(0, "date", date)
        parts.append(df)
    out = pd.concat(parts).merge(sp[["date", "hour", "system_lambda"]], on=["date", "hour"])
    out = out[["date", "hour", "system_lambda", "source", "price", "mw"]].sort_values(["date", "hour", "source", "price"])
    out.to_csv(d / "winter_check" / "offer_stack.csv", index=False)
    w = out.assign(col=out.source + "_" + out.price.fillna(0).astype(int).astype(str)).pivot_table(index=["date", "hour", "system_lambda"], columns="col", values="mw")
    top = w.sort_index(level="system_lambda", ascending=False).head(5)
    print((top[["ercot_100", "model_100", "ercot_1000", "model_1000", "ercot_out_0", "model_out_0", "ercot_hsl_0", "model_pmax_0"]] / 1e3).round(2).to_string())


if __name__ == "__main__":
    main()
