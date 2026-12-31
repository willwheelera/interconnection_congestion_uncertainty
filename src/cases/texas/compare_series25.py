"""Compare TAMU Texas2k_series25 with ACTIVSg2000 (raw MATPOWER files plus our levfull results).

Writes results/series25_compare/report.txt.  Run: uv run python -m src.cases.texas.compare_series25
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
NEW_M = ROOT / "texas_model/Texas2k_series2025/Texas2k_series25_case1_summerpeak/Texas2k_series25_case1_summerpeak.m"
NEW_ZONES = ROOT / "texas_model/Texas2k_series2025/bus_zones.csv"
OLD_M = ROOT / "texas_model/ACTIVSg2000/ACTIVSg2000.m"
OLD_JSON = ROOT / "data/activsg2000.json"
RUN = ROOT / "results/activsg2000_v12_levfull/main_run_v2/analysis/law_compare/per_constraint.csv"
OUT = ROOT / "results/series25_compare/report.txt"
ZONE_MAP = {"NorthC": "NCENT", "SouthC": "SCENT", "Southern": "SOUTH", "FarWest": "FWEST"}


def parse_m(path: Path) -> dict:
    """Blocks mpc.bus/gen/gencost/branch -> float arrays; mpc.genfuel/gentype/bus_name -> string lists."""
    text = path.read_text()
    out = {}
    for name, body in re.findall(r"mpc\.(\w+)\s*=\s*\[(.*?)\];", text, re.S):
        rows = [re.sub(r"%.*", "", ln).replace(";", " ").split() for ln in body.splitlines()]
        out[name] = np.array([[float(v) for v in r] for r in rows if r])
    for name, body in re.findall(r"mpc\.(\w+)\s*=\s*\{(.*?)\};", text, re.S):
        out[name] = re.findall(r"'([^']*)'", body)
    return out


def marginal_at_pmax(cost_row: np.ndarray, pmax: float) -> float:
    """Derivative of the type 2 polynomial cost (row: type, su, sd, n, coefs high to low) at pmax."""
    n = int(cost_row[3])
    return float(np.polyval(np.polyder(cost_row[4:4 + n]), pmax)) if n > 1 else 0.0


def weighted_median(v: np.ndarray, w: np.ndarray) -> float:
    """Weight-w median of v (N,)."""
    i = np.argsort(v)
    c = np.cumsum(w[i])
    return float(v[i][np.searchsorted(c, c[-1] / 2)])


def branch_table(m: dict) -> pd.DataFrame:
    """Branches with occurrence index among parallels, kV, type, x, rateA, status."""
    kv = dict(zip(m["bus"][:, 0].astype(int), m["bus"][:, 9]))
    b = m["branch"]
    df = pd.DataFrame({"f": b[:, 0].astype(int), "t": b[:, 1].astype(int), "x": b[:, 3], "rate": b[:, 5],
                       "on": b[:, 10] > 0, "idx": np.arange(1, len(b) + 1)})
    df["kv"] = df.f.map(kv)
    df["xfmr"] = df.f.map(kv) != df.t.map(kv)
    df["k"] = df.groupby(["f", "t"]).cumcount()
    return df


def gen_table(m: dict) -> pd.DataFrame:
    """Generators with bus, fuel, type, status, Pmax, marginal cost at Pmax."""
    g = m["gen"]
    mc = [marginal_at_pmax(c, p) for c, p in zip(m["gencost"], g[:, 8])]
    return pd.DataFrame({"bus": g[:, 0].astype(int), "fuel": m["genfuel"], "type": m["gentype"],
                         "on": g[:, 7] > 0, "pmax": g[:, 8], "mc": mc})


def size_section(o, n, zo, zn) -> str:
    """Section 1: sizes and load by weather zone."""
    s = ["1. SIZE", f"{'':22s}{'old':>10s}{'new':>10s}"]
    for lab, a, b in [("buses", len(o['bus']), len(n['bus'])), ("branches", len(o['branch']), len(n['branch'])),
                      ("  lines", (~o['bt'].xfmr).sum(), (~n['bt'].xfmr).sum()),
                      ("  transformers", o['bt'].xfmr.sum(), n['bt'].xfmr.sum()),
                      ("total load MW", o['bus'][:, 2].sum(), n['bus'][:, 2].sum())]:
        s.append(f"{lab:22s}{a:10.0f}{b:10.0f}")
    lo = pd.Series(o["bus"][:, 2], index=o["bus"][:, 0].astype(int)).groupby(zo).sum()
    ln = pd.Series(n["bus"][:, 2], index=n["bus"][:, 0].astype(int)).groupby(zn).sum()
    s.append("load MW by zone (old zones renamed to new codes)")
    for z in sorted(set(lo.index) | set(ln.index)):
        s.append(f"  {z:20s}{lo.get(z, 0):10.0f}{ln.get(z, 0):10.0f}")
    return "\n".join(s)


def fleet_section(go, gn) -> str:
    """Section 2: count, in-service MW, zero-cost share, MW-weighted median marginal cost by fuel."""
    s = ["2. FLEET (in-service units; mc = d cost/dP at Pmax, $/MWh)",
         f"{'fuel':10s}{'n_old':>7s}{'MW_old':>9s}{'zc_old':>8s}{'mc_old':>8s}{'n_new':>7s}{'MW_new':>9s}{'zc_new':>8s}{'mc_new':>8s}"]
    go, gn = go[go.on], gn[gn.on]
    for f in sorted(set(go.fuel) | set(gn.fuel)):
        row = f"{f:10s}"
        for g in (go, gn):
            d = g[g.fuel == f]
            if len(d) == 0:
                row += f"{0:7d}{0:9.0f}{'-':>8s}{'-':>8s}"
                continue
            row += f"{len(d):7d}{d.pmax.sum():9.0f}{(d.mc.abs() < 1e-9).mean():8.2f}"
            row += f"{weighted_median(d.mc.values, d.pmax.values + 1e-9):8.2f}"
        s.append(row)
    s.append(f"{'total':10s}{len(go):7d}{go.pmax.sum():9.0f}{'':16s}{len(gn):7d}{gn.pmax.sum():9.0f}")
    st = [t for t in set(go.fuel) | set(gn.fuel) if re.search("batt|stor|hydro_ps", t, re.I)]
    s.append(f"storage-like fuels present: {st or 'none'}; gentype values old {sorted(set(go.type))} new {sorted(set(gn.type))}")
    return "\n".join(s)


def merge_branches(bo, bn) -> pd.DataFrame:
    """Old branches left-joined to new on (from, to, k-th parallel); suffix _n for new."""
    return bo.merge(bn, on=["f", "t", "k"], how="left", suffixes=("", "_n"), indicator=True)


def overlap_section(o, n, bo, bn, go, gn) -> str:
    """Section 3: bus, branch, generator overlap."""
    ko = dict(zip(o["bus"][:, 0].astype(int), o["bus"][:, 9]))
    kn = dict(zip(n["bus"][:, 0].astype(int), n["bus"][:, 9]))
    common = set(ko) & set(kn)
    same_kv = sum(ko[b] == kn[b] for b in common)
    nm_o, nm_n = dict(zip(o["bus"][:, 0].astype(int), o["bus_name"])), dict(zip(n["bus"][:, 0].astype(int), n["bus_name"]))
    same_nm = sum(nm_o[b] == nm_n[b] for b in common)
    s = ["3. NETWORK OVERLAP",
         f"old buses present in new: {len(common)}/{len(ko)}; same kV: {same_kv}; same name: {same_nm}",
         "new buses not in old by kV: " + str(dict(Counter(kn[b] for b in set(kn) - set(ko)))),
         "old buses not in new by kV: " + str(dict(Counter(ko[b] for b in set(ko) - set(kn))))]
    j = merge_branches(bo, bn)
    hit = j[j._merge == "both"]
    sx = (np.abs(hit.x - hit.x_n) <= 0.01 * np.abs(hit.x)).sum()
    sr = (np.abs(hit.rate - hit.rate_n) <= 0.01 * hit.rate).sum()
    both = ((np.abs(hit.x - hit.x_n) <= 0.01 * np.abs(hit.x)) & (np.abs(hit.rate - hit.rate_n) <= 0.01 * hit.rate)).sum()
    s.append(f"old branches (from,to,k-th parallel) in new: {len(hit)}/{len(bo)}; of those same x: {sx}, same rateA: {sr}, both: {both}")
    key_o = set(zip(bo.f, bo.t, bo.k))
    new_only = bn[[(f, t, k) not in key_o for f, t, k in zip(bn.f, bn.t, bn.k)]]
    s.append(f"new branches not in old: {len(new_only)} (of which transformers {new_only.xfmr.sum()}); by kV: "
             + str(dict(Counter(new_only.kv))))
    cnt = lambda g: Counter(zip(g.bus, g.fuel))
    co, cn = cnt(go), cnt(gn)
    m_gen = sum(min(v, cn[k]) for k, v in co.items())
    bus_only = len({b for b, _ in co} & {b for b, _ in cn})
    s.append(f"old gens with same (bus, fuel) in new (multiset): {m_gen}/{len(go)}; new gens total {len(gn)}, "
             f"new not matched {len(gn) - m_gen}; old gen buses also gen buses in new: {bus_only}/{len({b for b, _ in co})}")
    nm = go.merge(gn.groupby(["bus", "fuel"]).pmax.sum().rename("pmax_n").reset_index(), on=["bus", "fuel"], how="inner")
    nm_tot = go.groupby(["bus", "fuel"]).pmax.sum().rename("po").reset_index().merge(
        gn.groupby(["bus", "fuel"]).pmax.sum().rename("pn").reset_index(), on=["bus", "fuel"])
    s.append(f"matched (bus,fuel) groups {len(nm_tot)}: Pmax equal within 1%: {(np.abs(nm_tot.po - nm_tot.pn) <= 0.01 * nm_tot.po).sum()}")
    return "\n".join(s)


def results_section(bo, bn, kn) -> str:
    """Section 4: top 15 levfull bernoulli constraints and queue candidate buses vs series25."""
    from src.cases.registry import get_case
    d = pd.read_csv(RUN)
    d = d[d.law == "bernoulli"].assign(a=lambda x: x["mean"].abs()).nlargest(15, "a")
    bo_i, key_n = bo.set_index("idx"), {(f, t, k): (x, r) for f, t, k, x, r in zip(bn.f, bn.t, bn.k, bn.x, bn.rate)}

    def look(i):
        r = bo_i.loc[int(i)]
        v = key_n.get((r.f, r.t, r.k))
        return f"{int(r.f)}-{int(r.t)}#{r.k} {r.kv:.0f}kV old rate {r.rate:.0f}: " + (
            "ABSENT" if v is None else f"new rate {v[1]:.0f}, x old/new {r.x:.4f}/{v[0]:.4f}")
    s = ["4. LEVFULL TOP-15 CONSTRAINTS (bernoulli, by mean |mu|); old branch index = row in .m = JSON key"]
    for c, mu in zip(d.constraint, d["mean"]):
        p = c.split(":")
        s.append(f"{c} mean {mu:.1f}")
        s.append("   mon: " + look(p[-1]))
        if p[0] == "ctg":
            s.append("   ctg: " + look(p[1]))
    cand = get_case("activsg2000_v12_levfull").candidates()
    buses = [int(c["bus"]) for c in cand]
    miss = [b for b in buses if b not in kn]
    s.append(f"queue candidates {len(cand)}: buses missing in series25: {len(miss)} {miss[:10]}")
    return "\n".join(s)


def ratings_section(bo, bn) -> str:
    """Section 5: median rateA by kV, lines only, old vs new."""
    s = ["5. LINE RATINGS (median rateA MW, lines only)", f"{'kV':>6s}{'n_old':>7s}{'med_old':>9s}{'n_new':>7s}{'med_new':>9s}"]
    lo, ln = bo[~bo.xfmr], bn[~bn.xfmr]
    for kv in sorted(set(lo.kv) | set(ln.kv)):
        a, b = lo[lo.kv == kv].rate, ln[ln.kv == kv].rate
        s.append(f"{kv:6.0f}{len(a):7d}{a.median() if len(a) else float('nan'):9.0f}{len(b):7d}{b.median() if len(b) else float('nan'):9.0f}")
    return "\n".join(s)


def main():
    o, n = parse_m(OLD_M), parse_m(NEW_M)
    zj = json.loads(OLD_JSON.read_text())["elements"]["bus"]
    zo = {int(b): ZONE_MAP.get(v["zone"], v["zone"].upper()) for b, v in zj.items()}
    zn = pd.read_csv(NEW_ZONES).set_index("bus").zone.to_dict()
    o["bt"], n["bt"] = branch_table(o), branch_table(n)
    go, gn = gen_table(o), gen_table(n)
    parse = {k: (v.shape if hasattr(v, "shape") else len(v)) for k, v in {**{"old_" + a: b for a, b in o.items() if a != "bt"},
             **{"new_" + a: b for a, b in n.items() if a != "bt"}}.items()}
    kn = {int(b) for b in n["bus"][:, 0]}
    parts = ["PARSE SIZES " + str(parse),
             f"branches out of service old/new: {(~o['bt'].on).sum()}/{(~n['bt'].on).sum()}",
             size_section(o, n, pd.Series(o["bus"][:, 0].astype(int)).map(zo).values, pd.Series(n["bus"][:, 0].astype(int)).map(zn).values),
             fleet_section(go, gn), overlap_section(o, n, o["bt"], n["bt"], go, gn),
             results_section(o["bt"], n["bt"], kn), ratings_section(o["bt"], n["bt"])]
    rep = "\n\n".join(parts)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(rep + "\n")
    print(rep)


if __name__ == "__main__":
    main()
