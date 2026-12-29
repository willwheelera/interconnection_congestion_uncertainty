"""Analyze a full-year hour screen: congestion concentration and candidate hour-selection rules."""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ALWAYS_FRAC = 0.5
THRESHOLDS = (100, 300, 1000)


def load_screen(d):
    """Return per-config |mu| long table and solve table."""
    mu = pd.read_parquet(Path(d) / "mu_cache.parquet")
    mu["mu"] = mu["mu"].abs().astype("float32")
    return mu, pd.read_parquet(Path(d) / "solve_cache.parquet")


def hour_matrix(mu, hours):
    """Dense hour x constraint matrix of max over configs of |mu|."""
    mx = mu.groupby(["hour", "constraint"], sort=False)["mu"].max().unstack(fill_value=0.0)
    return mx.reindex(hours, fill_value=0.0)


def constraint_summary(mu, M, n_hours):
    """Per constraint: mean |mu| per config, congestion fractions, max."""
    per_cfg = mu.groupby(["constraint", "config"])["mu"].sum().unstack(fill_value=0.0) / n_hours
    per_cfg.columns = ["mean_" + c for c in per_cfg.columns]
    s = per_cfg.reindex(M.columns, fill_value=0.0)
    s["frac_pos"] = (M > 0).mean()
    s["frac_gt100"] = (M > 100).mean()
    s["max"] = M.max()
    s["always"] = s["frac_pos"] > ALWAYS_FRAC
    return s


def hours_to_hold(M, q):
    """Fewest hours holding fraction q of each constraint's annual sum."""
    v = -np.sort(-M.to_numpy(), axis=0)
    csum = np.cumsum(v, axis=0)
    tot = csum[-1]
    n = (csum < q * tot).sum(axis=0) + 1
    return pd.Series(np.where(tot > 0, n, 0), index=M.columns)


def concentration(M, summ):
    t = pd.DataFrame({f"h{int(q*100)}": hours_to_hold(M, q) for q in (0.5, 0.9, 0.99)})
    t["always"] = summ["always"]
    return t


def outside_share(M, sel):
    tot = M.sum()
    out = M[~sel].sum()
    return (out / tot.where(tot > 0)).fillna(0.0)


def build_rules(M, summ):
    """Boolean selection per rule over hours."""
    ok = M.loc[:, ~summ["always"]]
    p99 = M.loc[:, summ["always"]].quantile(0.99)
    alw = (M.loc[:, summ["always"]] > p99).any(axis=1)
    rules = {}
    for T in THRESHOLDS:
        rules[f"T{T}"] = (ok > T).any(axis=1)
        rules[f"T{T}+alwp99"] = rules[f"T{T}"] | alw
    return rules


def cover_hours(M, cols, q):
    """Union over constraints of the top hours holding fraction q of each one's sum."""
    v = M[cols].to_numpy()
    order = np.argsort(-v, axis=0)
    cs = np.cumsum(np.take_along_axis(v, order, axis=0), axis=0)
    keep = (cs - np.take_along_axis(v, order, axis=0)) < q * cs[-1]
    keep &= np.take_along_axis(v, order, axis=0) > 0
    sel = np.zeros(len(M), bool)
    sel[order[keep]] = True
    return pd.Series(sel, index=M.index)


def cover_rules(M, summ, material):
    cols = M.columns[~summ["always"] & (M.mean() >= material)]
    return {f"cover{int(q*100)}": cover_hours(M, cols, q) for q in (0.9, 0.99)}


def rule_table(M, rules, material):
    """Share outside over all constraints and over material ones (annual mean >= material $/MWh)."""
    mat = M.mean() >= material
    rows = []
    for name, sel in rules.items():
        sh = outside_share(M, sel)
        shm = sh[mat]
        absout = M[~sel].sum() / len(M)
        rows.append(dict(rule=name, hours=int(sel.sum()), max_share=shm.max(),
                         median_share=shm.median(), worst=shm.idxmax(),
                         max_abs_outside=absout.max(), worst_abs=absout.idxmax(),
                         n_material=int(mat.sum())))
    return pd.DataFrame(rows)


def hourly_load(snap_dir):
    rows = []
    for f in sorted(glob.glob(str(Path(snap_dir) / "20??_??.json"))):
        rows += [(s["timestamp"], s["total_mw"]) for s in json.load(open(f))["snapshots"]]
    return pd.Series(dict(rows))


def compare_small(summ, M, small_dir, hours_csv, rules):
    """Where full-year >$100 constraints show up in the small screen, by stratum."""
    mu = pd.read_parquet(Path(small_dir) / "mu_cache.parquet")
    mu["mu"] = mu["mu"].abs()
    hmax = mu.groupby(["hour", "constraint"])["mu"].max().reset_index()
    strata = pd.read_csv(hours_csv).set_index("hour")["stratum"]
    big = hmax[hmax["mu"] > 100]
    big = big.assign(stratum=big["hour"].map(strata))
    full_big = summ.index[summ["max"] > 100]
    seen = big[big["constraint"].isin(full_big)]
    by_stratum = seen.groupby("stratum")["constraint"].nunique()
    return len(full_big), seen["constraint"].nunique(), by_stratum


def load_overlap(sel, load):
    load = load.reindex(sel.index)
    top50 = load.nlargest(50).index
    top10 = load[load >= load.quantile(0.9)].index
    s = sel[sel].index
    return int(s.isin(top50).sum()), float(s.isin(top10).mean())


def shed_report(solve, rules):
    shed = solve[solve["load_shed_mw"] > 1e-6]["hour"].unique()
    return len(shed), {k: int(pd.Index(shed).isin(v[v].index).sum()) for k, v in rules.items()}


def exclusion_mask(hours, ranges):
    """True for hours inside any 'start,end' range (inclusive timestamps)."""
    h = pd.to_datetime(pd.Index(hours))
    bad = np.zeros(len(h), bool)
    for r in ranges:
        lo, hi = (pd.Timestamp(x) for x in r.split(","))
        bad |= (h >= lo) & (h <= hi)
    return bad


def hourly_wind_cf(snap_dir):
    rows = []
    for f in sorted(glob.glob(str(Path(snap_dir) / "20??_??.json"))):
        rows += [(s["timestamp"], s["renewable_cf"]["Wind"]) for s in json.load(open(f))["snapshots"]]
    return pd.Series(dict(rows))


def split_table(M, fracs, material=1.0):
    """Frequent/rare split at several f; spike hours of rare constraints; share outside them."""
    rows = []
    for f in fracs:
        freq = (M > 100).mean() > f
        spike = (M.loc[:, ~freq] > 100).any(axis=1)
        rare = M.loc[:, ~freq]
        sh = outside_share(rare, spike)[rare.mean() >= material]
        rows.append(dict(f=f, n_frequent=int(freq.sum()), spike_hours=int(spike.sum()),
                         max_rare_share_outside=sh.max(), worst=sh.idxmax()))
    return pd.DataFrame(rows)


def strata_labels(load, wind, hours):
    """16 strata: 4 load quantile bins x 4 wind cf quantile bins."""
    lb = pd.qcut(load.reindex(hours), 4, labels=False)
    wb = pd.qcut(wind.reindex(hours), 4, labels=False, duplicates="drop")
    return (lb * 4 + wb).to_numpy()


def hours_needed(X, strata, rel=0.05):
    """Hours for relative se rel, SRS and proportional stratified; X is hours x series."""
    N = len(X)
    mean = X.mean(axis=0)
    v_srs = X.var(axis=0, ddof=1)
    v_str = sum((strata == k).mean() * X[strata == k].var(axis=0, ddof=1) for k in np.unique(strata))
    out = {}
    for name, v in (("srs", v_srs), ("strat", v_str)):
        n0 = v / (rel * mean) ** 2
        out[name] = n0 / (1 + n0 / N)
    return mean, out


def sampling_table(mu, M, hours, strata, f, hours_pop, material=1.0):
    """Hours needed for frequent constraints: levels and paired differences vs none."""
    cols = M.columns[(M > 100).mean() > f]
    cfgs = {c: hour_matrix(mu[mu["config"].eq(c) & mu["constraint"].isin(cols)], hours)
            .reindex(columns=cols, fill_value=0.0).loc[hours_pop] for c in mu["config"].unique()}
    series = {"level_all": cfgs["all"], "level_none": cfgs["none"]}
    for c in cfgs:
        if c == "all" or c.startswith("group:"):
            series[f"diff_{c}-none"] = cfgs[c] - cfgs["none"]
    rows = []
    for name, df in series.items():
        mean, need = hours_needed(df.to_numpy(np.float64), strata)
        t = pd.DataFrame({"series": name, "constraint": cols, "mean": mean, **need})
        rows.append(t[np.abs(t["mean"]) >= material])
    return pd.concat(rows, ignore_index=True)


def sampling_summary(t):
    g = t.assign(srs_=t["srs"], strat_=t["strat"]).groupby("series")
    rows = []
    for k, d in g:
        rows.append(dict(series=k, n=len(d), srs_median=d["srs"].median(), srs_max=d["srs"].max(),
                         srs_worst=d.loc[d["srs"].idxmax(), "constraint"],
                         strat_median=d["strat"].median(), strat_max=d["strat"].max(),
                         strat_worst=d.loc[d["strat"].idxmax(), "constraint"]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--small", default=None, help="earlier screen dir with hours.csv")
    ap.add_argument("--material", type=float, default=1.0, help="annual mean |mu| ($/MWh) for a constraint to count in share stats")
    ap.add_argument("--exclude", nargs="*", default=["2025-12-18 01:00,2025-12-18 06:00", "2025-04-17 00:00,2025-04-17 05:00"],
                    help="inclusive 'start,end' hour ranges to drop (bad data)")
    ap.add_argument("--f", type=float, default=0.01, help="frequent fraction for the sampling design")
    ap.add_argument("--snapshots", default="data/hour_snapshots")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mu, solve = load_screen(a.screen)
    hours = sorted(solve["hour"].unique())
    hours = [h for h, b in zip(hours, exclusion_mask(hours, a.exclude)) if not b]
    mu = mu[mu["hour"].isin(hours)]
    solve = solve[solve["hour"].isin(hours)]
    M = hour_matrix(mu, hours)
    summ = constraint_summary(mu, M, len(hours))
    summ.to_csv(out / "constraint_summary.csv")
    print(f"hours={len(hours)} constraints={M.shape[1]} ever>100={(summ['max']>100).sum()}")
    print("always-congested:", summ.index[summ["always"]].tolist())
    conc = concentration(M, summ)
    conc.to_csv(out / "concentration.csv")
    print(conc[conc["h50"] > 0].groupby("always")[["h50", "h90", "h99"]].describe().T.loc[
        lambda d: d.index.get_level_values(1).isin(["min", "50%", "max"])].round(0).to_string())
    rules = build_rules(M, summ) | cover_rules(M, summ, a.material)
    tab = rule_table(M, rules, a.material)
    tab.to_csv(out / "rules.csv", index=False)
    print(tab.round(4).to_string(index=False))
    pd.DataFrame(rules).to_csv(out / "rule_selection.csv")
    nshed, inrule = shed_report(solve, rules)
    print("load-shed hours:", nshed, "already selected:", inrule)
    load = hourly_load(a.snapshots)
    print("top50-load in T100, frac selected in top10% load:", load_overlap(rules["T100"], load))
    st = split_table(M, (0.005, 0.01, 0.05), a.material)
    st.to_csv(out / "split_table.csv", index=False)
    print(st.round(4).to_string(index=False))
    freq = (M > 100).mean() > a.f
    spike = (M.loc[:, ~freq] > 100).any(axis=1)
    pop = M.index[~spike.to_numpy()]
    strata = strata_labels(load, hourly_wind_cf(a.snapshots), pop)
    t = sampling_table(mu, M, hours, strata, a.f, pop)
    t.to_csv(out / "sampling_hours.csv", index=False)
    ss = sampling_summary(t)
    ss.to_csv(out / "sampling_summary.csv", index=False)
    print(f"f={a.f} population hours={len(pop)}")
    print(ss.round(0).to_string(index=False))
    if a.small:
        n_full, n_seen, strata = compare_small(summ, M, a.small, Path(a.small) / "hours.csv", rules)
        print(f"full>100: {n_full}; seen>100 in small: {n_seen}; by stratum: {strata.to_dict()}")


if __name__ == "__main__":
    main()
