"""Pick whole law-groups of a large queue to form a smaller, enumerable queue.

The groups are the blocks of the source case's `mrf_cobuild` law (fuel x location).  A subset
of whole groups keeps every project's attributes and build probability, and keeps the groups
that carry the within-group correlation.  Subsets are scored by how much they load the
constraints that carry mu in the source case: each group's loading of constraint c is the sum
over its projects of capacity_mw * |shift factor of the project's bus on c| (the same
sensitivities as `dependence.pair_overlap`), weighted by the constraint's E|mu|.

Usage:
    uv run python -m src.cases.select_group_subset --source activsg2000_v12_levfull \
        --size 20 --target lev20g
    (add --write to create data/<target case>/queue.json; without it only the choice is printed)
"""

import argparse
import json
from itertools import combinations

import numpy as np
from egret.data.model_data import ModelData

from src.cases.registry import get_case
from src.dependence.pair_overlap import load_weights, sensitivity_matrix
from src.model.scdcopf import build_audit_ptdf
from src.paths import DATA

MIN_LOAD_MW = 50.0     # a group "loads" a constraint when its summed MW leverage exceeds this
MIN_SHARED = 0.5       # least share of total E|mu| weight that two or more groups both load
MIN_FUELS = 2


def group_loading(S, cap, groups):
    """(n_groups, n_con) summed capacity x |shift factor| per group.

    S: (n_con, n_proj) sensitivities; cap: (n_proj,) MW; groups: lists of project indices.
    """
    mw = np.abs(S) * cap[None, :]
    return np.stack([mw[:, g].sum(1) for g in groups])


def subsets_of_size(sizes, total, max_groups=5):
    """(n_sub, k) index arrays of group subsets whose sizes sum to `total`, one array per k."""
    out = []
    for k in range(1, max_groups + 1):
        idx = np.array(list(combinations(range(len(sizes)), k)))
        out.append(idx[sizes[idx].sum(1) == total])
    return [a for a in out if len(a)]


def score_subsets(idx, L, w, fuels):
    """(leverage, shared share, n fuels) of each subset in idx (n_sub, k).

    leverage = sum_c w_c * (total MW loading of c); shared = weight share of constraints
    loaded above MIN_LOAD_MW by at least two groups of the subset.
    """
    Lg = L[idx]                                           # (n_sub, k, n_con)
    lev = Lg.sum(1) @ w
    shared = ((Lg > MIN_LOAD_MW).sum(1) >= 2) @ w / w.sum()
    nfuel = np.array([len({fuels[g] for g in row}) for row in idx])
    return lev, shared, nfuel


def choose_subset(sizes, fuels, L, w, total):
    """The subset of whole groups (sizes sum to total) with most leverage under the constraints.

    Requires >= MIN_FUELS fuels and shared share >= MIN_SHARED; returns sorted group indices.
    """
    best, best_lev = None, -np.inf
    for idx in subsets_of_size(sizes, total):
        lev, shared, nfuel = score_subsets(idx, L, w, fuels)
        ok = (shared >= MIN_SHARED) & (nfuel >= MIN_FUELS)
        if ok.any() and lev[ok].max() > best_lev:
            best_lev = lev[ok].max()
            best = idx[ok][lev[ok].argmax()]
    return sorted(int(g) for g in best)


def subset_queue(queue, groups, chosen):
    """(new queue dict, new groups): chosen groups' candidates, in group order, groups reindexed."""
    cands, new_groups = [], []
    for g in chosen:
        new_groups.append(list(range(len(cands), len(cands) + len(groups[g]))))
        cands += [queue["candidates"][i] for i in groups[g]]
    meta = {k: v for k, v in queue.items() if k != "candidates"}
    return {**meta, "candidates": cands, "groups": new_groups}, new_groups


def load_loading(case, groups):
    """(L (n_groups, n_con), w (n_con,), constraint names) for a case's candidates and groups."""
    wd = load_weights(case)
    cons = list(wd)
    md = ModelData.read(str(case.case_file))
    ptdf = build_audit_ptdf(md, case.case_file)
    bus_names = list(ptdf.buses_keys)
    pos = {b: k for k, b in enumerate(bus_names)}
    S = sensitivity_matrix(ptdf, cons, bus_names)
    cand = case.candidates()
    s = S[:, [pos[c["bus"]] for c in cand]]
    cap = np.array([c["capacity_mw"] for c in cand])
    return group_loading(s, cap, groups), np.array([wd[c] for c in cons]), cons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--target", required=True, help="tag; the case is activsg2000_v12_<tag>")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    case = get_case(args.source)
    queue = json.loads(case.candidates_file.read_text())
    groups = json.loads((case.data_dir / "laws" / "mrf_cobuild.json").read_text())["groups"]
    cands = case.candidates()
    sizes = np.array([len(g) for g in groups])
    fuels = [cands[g[0]]["fuel"] for g in groups]
    L, w, cons = load_loading(case, groups)
    chosen = choose_subset(sizes, fuels, L, w, args.size)
    lev, shared, nfuel = score_subsets(np.array([chosen]), L, w, fuels)
    print(f"chosen {chosen}: leverage {lev[0]:.4g}, shared {shared[0]:.2f}, fuels {nfuel[0]}; "
          f"best single groups leverage {np.sort(L @ w)[::-1][:4].round(0)}")
    new_q, _ = subset_queue(queue, groups, chosen)
    for g in chosen:
        top = np.argsort(-L[g] * w)[:3]
        print(f"group {g}: {fuels[g]} {queue['candidates'][groups[g][0]]['county']} size {sizes[g]} "
              f"top constraints {[cons[t] for t in top]}")
    if args.write:
        out = DATA / f"activsg2000_v12_{args.target}" / "queue.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(new_q, indent=1))
        print("wrote", out)


if __name__ == "__main__":
    main()
