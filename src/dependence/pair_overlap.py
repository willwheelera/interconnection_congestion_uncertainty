"""Do nearby queued projects load the same binding constraints?

    uv run python -m src.dependence.pair_overlap --case activsg2000_v12_lev3a3
Writes results/<case>/pair_overlap.parquet: one row per project pair (i < j) with distance_km,
overlap_cos, overlap_share and same_group.

Constraints: the mu columns of the stored results (lev3a3: dual_cache over the enumeration;
levfull: MCMC dual_samples), weighted by E|mu|.  Sensitivity s_i[c]: flow change on the
monitored line of constraint c per unit injected at project i's bus, withdrawn at the reference
bus; post-contingency PTDF for ctg:k:l constraints (EGRET VirtualPTDFMatrix).
"""

import argparse
import json

import numpy as np
import pandas as pd
from egret.data.model_data import ModelData
from scipy.stats import spearmanr

from src.cases.registry import get_case
from src.model.scdcopf import build_audit_ptdf

THRESH = 0.05
BINS_KM = (50.0, 200.0)


def load_weights(case):
    """({constraint: E|mu|}) over the stored samples/enumeration of the case."""
    path = case.dual_cache
    if not path.exists():
        path = case.results_dir / "mcmc" / "bernoulli" / "dual_samples.parquet"
    d = pd.read_parquet(path)
    mu = d["mu"].abs().mean()
    return {c: float(v) for c, v in mu.items() if v > 0}


def sensitivity_matrix(ptdf, constraints, bus_names):
    """(n_constraints, n_buses) flow sensitivity per injection at each bus (ref bus = 0)."""
    pos = {b: k for k, b in enumerate(bus_names)}
    S = np.zeros((len(constraints), len(bus_names)))
    for r, con in enumerate(constraints):
        kind, *rest = con.split(":")
        if kind == "base":
            row = ptdf._get_ptdf_row(rest[0])
        else:
            row = ptdf._get_contingency_row(rest[0], rest[1])
        for b, v in zip(ptdf.buses_keys_no_ref, row):
            S[r, pos[b]] = v
    return S


def weighted_cosine(s, w):
    """Weighted cosine similarity of the columns of s (n_con, n) with weights w (n_con,); (n, n)."""
    sw = s * np.sqrt(w)[:, None]
    nrm = np.linalg.norm(sw, axis=0)
    return (sw.T @ sw) / np.outer(nrm, nrm)


def loading_share(s, w, thresh=THRESH):
    """Share of a pair's combined weighted |s| on constraints where both exceed thresh; (n, n)."""
    a = np.abs(s) * w[:, None]
    big = (np.abs(s) > thresh).astype(float)
    shared = np.einsum("ci,cj,ci->ij", big, big, a) + np.einsum("ci,cj,cj->ij", big, big, a)
    total = a.sum(0)[:, None] + a.sum(0)[None, :]
    return shared / total


def haversine_km(lat, lon):
    """Great-circle distance matrix (n, n) in km from lat, lon in degrees, each (n,)."""
    la, lo = np.radians(lat), np.radians(lon)
    dla, dlo = la[:, None] - la[None, :], lo[:, None] - lo[None, :]
    h = np.sin(dla / 2) ** 2 + np.cos(la)[:, None] * np.cos(la)[None, :] * np.sin(dlo / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def group_labels(case):
    """Law-group index of each project (from the mrf_cobuild law), (n,)."""
    groups = json.loads((case.data_dir / "laws" / "mrf_cobuild.json").read_text())["groups"]
    lab = np.full(len(case.candidates()), -1)
    for k, g in enumerate(groups):
        lab[g] = k
    return lab


def pair_table(case):
    """DataFrame of all pairs i<j with distance, overlaps and same_group; plus (D, O) matrices."""
    w = load_weights(case)
    cons = list(w)
    md = ModelData.read(str(case.case_file))
    ptdf = build_audit_ptdf(md, case.case_file)
    buses = md.data["elements"]["bus"]
    bus_names = list(ptdf.buses_keys)
    S = sensitivity_matrix(ptdf, cons, bus_names)
    pos = {b: k for k, b in enumerate(bus_names)}
    cand = case.candidates()
    s = S[:, [pos[c["bus"]] for c in cand]]
    wv = np.array([w[c] for c in cons])
    cos, share = weighted_cosine(s, wv), loading_share(s, wv)
    D = haversine_km(np.array([buses[c["bus"]]["lat"] for c in cand]),
                     np.array([buses[c["bus"]]["lon"] for c in cand]))
    lab = group_labels(case)
    i, j = np.triu_indices(len(cand), 1)
    df = pd.DataFrame({"i": i, "j": j, "distance_km": D[i, j], "overlap_cos": cos[i, j],
                       "overlap_share": share[i, j], "same_group": lab[i] == lab[j]})
    return df, D, cos


def bootstrap_spearman(D, O, nboot=200, seed=0):
    """Spearman(overlap, distance) over pairs, with se from resampling projects; (rho, se)."""
    n = len(D)
    rng = np.random.default_rng(seed)

    def rho(idx):
        i, j = np.triu_indices(len(idx), 1)
        a, b = idx[i], idx[j]
        keep = a != b
        return spearmanr(O[a[keep], b[keep]], D[a[keep], b[keep]])[0]

    boots = [rho(rng.integers(0, n, n)) for _ in range(nboot)]
    return rho(np.arange(n)), float(np.std(boots, ddof=1))


def median_by_distance(df, col):
    """Median of `col` for pairs under 50 km, 50-200 km, over 200 km, and pair counts."""
    edges = [0.0, *BINS_KM, np.inf]
    cut = pd.cut(df["distance_km"], edges, right=False)
    g = df.groupby(cut, observed=False)[col]
    return g.median().to_numpy(), g.size().to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    case = get_case(ap.parse_args().case)
    df, D, O = pair_table(case)
    out = case.results_dir / "pair_overlap.parquet"
    df.to_parquet(out)
    rho, se = bootstrap_spearman(D, O)
    med, cnt = median_by_distance(df, "overlap_cos")
    meds, _ = median_by_distance(df, "overlap_share")
    print(f"{case.name}: {len(df)} pairs, wrote {out}")
    print(f"Spearman(overlap_cos, distance) = {rho:.3f} +- {se:.3f} (project bootstrap, 200)")
    print(f"median cos   <50/50-200/>200 km: {med.round(3)} counts {cnt}")
    print(f"median share <50/50-200/>200 km: {meds.round(3)}")
    print(f"same_group median cos {df[df.same_group].overlap_cos.median():.3f} "
          f"other {df[~df.same_group].overlap_cos.median():.3f}")


if __name__ == "__main__":
    main()
