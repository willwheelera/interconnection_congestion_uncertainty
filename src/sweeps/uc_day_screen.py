"""The transmission rows a day's UC model carries, and an audit of the rows it does not.

Row ids follow the hourly study (src.model.scdcopf): `base:{branch}` and `ctg:{contingency}:{branch}`.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from src.model.dropped_flows import TOL


def monitored_rows(m) -> set:
    """Rows in the model's hour blocks: set of (hour, constraint id)."""
    rows = set()
    for h, t in enumerate(m.TimePeriods):
        b = m.TransmissionBlock[t]
        names = b._PTDF.branches_keys_masked
        rows |= {(h, f"base:{names[i]}") for i in b._idx_monitored}
        rows |= {(h, f"ctg:{cn}:{names[i]}") for cn, i in b._contingencies_monitored}
    return rows


def contingency_lodf(ptdf):
    """(contingency names, outaged branch index (K,), LODF (n_branch, K)) in double precision.

    Built from the branches' resistance and reactance alone: dense DC PTDF with the reference bus removed,
    LODF[:, k] = (PTDF[:, from_k] - PTDF[:, to_k]) / (1 - (PTDF[k, from_k] - PTDF[k, to_k]))."""
    br = [ptdf._branches[n] for n in ptdf.branches_keys]
    bus = ptdf._busname_to_index_map
    fr = np.array([bus[x["from_bus"]] for x in br])
    to = np.array([bus[x["to_bus"]] for x in br])
    n, nb = len(br), len(bus)
    b = np.array([-x["reactance"] / (x["resistance"] ** 2 + x["reactance"] ** 2) for x in br])
    A = sp.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[np.arange(n), np.arange(n)], np.r_[fr, to])), shape=(n, nb))
    keep = np.flatnonzero(np.arange(nb) != bus[ptdf._reference_bus])
    DA = sp.diags(b) @ A
    Bred = (A.T @ DA).tocsc()[keep][:, keep]
    X = np.zeros((nb, nb))
    X[np.ix_(keep, keep)] = spl.splu(Bred).solve(np.eye(len(keep)))
    names = list(ptdf.contingencies)
    out = np.array([ptdf._branchname_to_index_map[ptdf.contingency_compensators[c].branch_out] for c in names])
    PX = (DA @ X)
    cols = PX[:, fr[out]] - PX[:, to[out]]
    return names, out, cols / (1.0 - cols[out, np.arange(len(out))])[None, :]


def audit_unmodeled(m) -> dict:
    """Independent check of every contingency in every hour against the rows the model carries.

    Post-contingency flow = EGRET base flow of the final dispatch + dense double-precision LODF (contingency_lodf)
    times the outaged branch's flow, no reachability skip.  Over (contingency, branch) pairs and base branches
    with no row in that hour: worst overload above the limit (pu, 0 if none) and largest loading |f|/limit.
    "outside_set": only contingencies with no row in any hour.  lodf_vs_egret_max_diff_pu compares the LODF
    flows with EGRET's calculate_PFV_delta for 5 contingencies in hour 0."""
    blocks = [m.TransmissionBlock[t] for t in m.TimePeriods]
    ptdf0 = blocks[0]._PTDF
    names, out, L = contingency_lodf(ptdf0)
    cn_idx = {c: j for j, c in enumerate(names)}
    br_idx = ptdf0._branchname_to_index_map
    lim = ptdf0.contingency_limits_array
    in_set = np.zeros(len(names), dtype=bool)
    for b in blocks:
        in_set[[cn_idx[c] for c, _ in b._contingencies_monitored]] = True
    res = {"worst": -np.inf, "load": 0.0, "worst_out": -np.inf, "load_out": 0.0, "n_over": 0,
           "base_worst": -np.inf, "base_load": 0.0}
    for h, b in enumerate(blocks):
        ptdf = b._PTDF
        f, _, va = ptdf.calculate_PFV(b)
        carried = np.zeros(L.shape, dtype=bool)
        mon = np.array([(cn_idx[c], br_idx[ptdf.branches_keys_masked[i]]) for c, i in b._contingencies_monitored], dtype=int).reshape(-1, 2)
        carried[mon[:, 1], mon[:, 0]] = True
        carried[out, np.arange(len(out))] = True
        post = np.abs(L * f[out][None, :] + f[:, None])
        load = post / lim[:, None]
        post -= lim[:, None]
        post[carried] = -np.inf
        load[carried] = 0.0
        res["worst"], res["load"] = max(res["worst"], post.max()), max(res["load"], load.max())
        res["worst_out"] = max(res["worst_out"], post[:, ~in_set].max(initial=-np.inf))
        res["load_out"] = max(res["load_out"], load[:, ~in_set].max(initial=0.0))
        res["n_over"] += int((post > TOL).sum())
        if h == 0:
            diff = max(np.delete(np.abs(ptdf.calculate_PFV_delta(names[j], f, va) - L[:, j] * f[out[j]]), out[j]).max()
                       for j in np.linspace(0, len(names) - 1, 5, dtype=int))
        base_carried = np.zeros(len(f), dtype=bool)
        base_carried[[br_idx[ptdf.branches_keys_masked[i]] for i in b._idx_monitored]] = True
        bl = np.where(base_carried, -np.inf, np.abs(f) - ptdf.branch_limits_array)
        res["base_worst"] = max(res["base_worst"], bl.max())
        res["base_load"] = max(res["base_load"], (np.abs(f) / ptdf.branch_limits_array)[~base_carried].max())
    return {"worst_overload_pu": max(res["worst"], 0.0), "max_loading": res["load"],
            "worst_overload_pu_outside_set": max(res["worst_out"], 0.0), "max_loading_outside_set": res["load_out"],
            "n_over": res["n_over"], "base_worst_overload_pu": max(res["base_worst"], 0.0), "base_max_loading": res["base_load"],
            "lodf_vs_egret_max_diff_pu": float(diff)}


def screened_record(date, mip_rows, lp_rows, dual_rows) -> dict:
    """Per-date record: contingency names with rows in the final model and every row.

    mip_rows, lp_rows: sets of (hour, id) after the MIP / LP stage (lp_rows contains mip_rows);
    dual_rows: (hour, id, signed dual) of the LP.  Each row is [hour, id, stage added, LP dual or null]."""
    dual = {(h, c): d for h, c, d in dual_rows}
    rows = [[h, c, "mip" if (h, c) in mip_rows else "lp", dual.get((h, c))] for h, c in sorted(lp_rows)]
    names = sorted({c.split(":")[1] for _, c, _, _ in rows if c.startswith("ctg:")})
    return {"date": date, "contingencies": names, "n_rows": len(rows),
            "n_binding_rows": sum(r[3] is not None for r in rows), "rows": rows}
