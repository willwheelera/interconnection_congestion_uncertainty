"""Compare UC and hourly-dispatch congestion duals from `uc_vs_dispatch` output.

For constraints with sizable prices (daily mean |mu| above --min-mu in either model, in at least one
build of that day):
  (a) level: across constraints, correlation and median relative difference of daily mean |mu|;
  (b) change: Delta = build - no-build of daily mean |mu| for each model; correlation across
      (constraint, build) pairs, regression slope of UC on dispatch, fraction of pairs with the same
      sign (pairs with both |Delta| above --min-delta);
  (c) the same for daily mean LMP at the --n-buses buses with the largest LMP spread;
  secondary: hourly-level correlation of mu, and commitment changes between builds.

Usage:
    uv run python -m src.sweeps.uc_vs_dispatch_compare --case activsg2000_v12_levfull
"""

import argparse
import json

import numpy as np
import pandas as pd

from src.cases import registry


def load(out, name):
    """All per-(build, day) parquet files of one kind, with build and day columns."""
    parts = []
    for f in sorted((out / name).glob("*.parquet")):
        build, day = f.stem.rsplit("_", 1)
        parts.append(pd.read_parquet(f).assign(build=build, day=day))
    return pd.concat(parts, ignore_index=True)


def daily_mean_mu(mu):
    """Daily mean |mu| (constraint x build x day x model), zeros filled for the 24 hours."""
    g = mu.assign(a=mu.mu.abs()).groupby(["model", "build", "day", "constraint"]).a.sum() / 24.0
    w = g.unstack("model").fillna(0.0)
    return w.rename(columns={"uc": "uc", "dispatch": "dispatch"}).reset_index()


def stats(x, y, min_delta=0.0):
    """Correlation, slope of y on x, sign agreement among pairs with both |.| > min_delta."""
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return dict(n=len(x), corr=np.nan, slope=np.nan, sign=np.nan, n_sign=0)
    keep = (np.abs(x) > min_delta) & (np.abs(y) > min_delta)
    sign = np.mean(np.sign(x[keep]) == np.sign(y[keep])) if keep.any() else np.nan
    return dict(n=len(x), corr=np.corrcoef(x, y)[0, 1], slope=np.polyfit(x, y, 1)[0],
                sign=sign, n_sign=int(keep.sum()))


def level_stats(d, min_mu):
    """(a): per day, correlation and median relative difference across sizable constraints."""
    rows = []
    for day, g in list(d.groupby("day")) + [("all", d)]:
        g = g[(g[["uc", "dispatch"]].max(axis=1) > min_mu)]
        s = stats(g.dispatch.to_numpy(), g.uc.to_numpy())
        rel = ((g.uc - g.dispatch).abs() / g[["uc", "dispatch"]].max(axis=1)).median()
        rows.append(dict(day=day, **s, median_rel_diff=rel))
    return pd.DataFrame(rows)


def delta_table(d, value_cols=("uc", "dispatch")):
    """Delta = build - none for each (constraint, build, day)."""
    none = d[d.build == "none"].set_index(["day", "constraint"])[list(value_cols)]
    b = d[d.build != "none"].set_index(["day", "constraint"])
    j = b.join(none, rsuffix="_none", how="left").fillna(0.0)
    for c in value_cols:
        j[f"d_{c}"] = j[c] - j[f"{c}_none"]
    return j.reset_index()


def delta_stats(dl, min_mu, min_delta):
    """(b): per day and overall, Delta agreement over sizable constraints."""
    dl = dl[dl[["uc", "dispatch", "uc_none", "dispatch_none"]].max(axis=1) > min_mu]
    rows = []
    for day, g in list(dl.groupby("day")) + [("all", dl)]:
        rows.append(dict(day=day, **stats(g.d_dispatch.to_numpy(), g.d_uc.to_numpy(), min_delta)))
    return pd.DataFrame(rows)


def lmp_daily(lmp):
    """Daily mean LMP per (model, build, day, bus), wide in model."""
    g = lmp.groupby(["model", "build", "day", "bus"]).lmp.mean().unstack("model")
    return g.reset_index()


def lmp_delta_stats(l, n_buses, min_delta):
    """(c): Delta-LMP agreement at the n_buses buses with the largest spread of dispatch LMP."""
    spread = l.groupby("bus").dispatch.std().nlargest(n_buses).index
    l = l[l.bus.isin(spread)].rename(columns={"bus": "constraint"})
    dl = delta_table(l)
    rows = [dict(day=day, **stats(g.d_dispatch.to_numpy(), g.d_uc.to_numpy(), min_delta))
            for day, g in list(dl.groupby("day")) + [("all", dl)]]
    lv = [dict(day=day, **stats(g.dispatch.to_numpy(), g.uc.to_numpy()))
          for day, g in list(l.groupby("day")) + [("all", l)]]
    return pd.DataFrame(lv), pd.DataFrame(rows)


def hourly_stats(mu, min_mu):
    """Secondary: correlation of hourly |mu| over (build, day, hour, constraint) with either > min_mu."""
    w = (mu.assign(a=mu.mu.abs()).groupby(["build", "day", "hour", "constraint", "model"]).a.sum()
         .unstack("model").fillna(0.0).reset_index())
    w = w[w[["uc", "dispatch"]].max(axis=1) > min_mu]
    return {day: stats(g.dispatch.to_numpy(), g.uc.to_numpy()) for day, g in
            list(w.groupby("day")) + [("all", w)]}


def commitment_change(commit):
    """Number of (unit, hour) commitment states differing from the no-build commitment, per build, day."""
    p = commit.pivot_table(index=["day", "generator", "hour"], columns="build", values="on")
    return {(day, b): int((g[b].notna() & g["none"].notna() & (g[b] != g["none"])).sum()) for day, g in p.groupby(level="day")
            for b in p.columns if b != "none"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="activsg2000_v12_levfull")
    ap.add_argument("--min-mu", type=float, default=50.0, help="$/MW daily mean |mu| to count as sizable")
    ap.add_argument("--min-delta", type=float, default=5.0, help="$/MW |Delta| for the sign check")
    ap.add_argument("--n-buses", type=int, default=10)
    ap.add_argument("--sub", default="uc_vs_dispatch", help="results subdirectory")
    a = ap.parse_args()
    out = registry.get(a.case).results_dir / a.sub
    mu, lmp, commit = load(out, "mu"), load(out, "lmp"), load(out, "commit")
    pd.set_option("display.width", 200)
    d = daily_mean_mu(mu)
    print("(a) level of daily mean |mu|, sizable constraints\n", level_stats(d, a.min_mu).round(3))
    print("(b) Delta (build - none) of daily mean |mu|\n",
          delta_stats(delta_table(d), a.min_mu, a.min_delta).round(3))
    lv, ld = lmp_delta_stats(lmp_daily(lmp), a.n_buses, 0.5)
    print("(c) daily mean LMP level, top-spread buses\n", lv.round(3))
    print("(c) Delta LMP\n", ld.round(3))
    print("hourly |mu| agreement\n", pd.DataFrame(hourly_stats(mu, a.min_mu)).T.round(3))
    cc = commitment_change(commit)
    print("commitment: (unit,hour) states changed vs no-build:", json.dumps({f"{k[0]} {k[1]}": v for k, v in cc.items()}))


if __name__ == "__main__":
    main()
