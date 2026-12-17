"""Exact within-group correlation of the cobuild law, and the coupling that hits a target.

Groups have at most ~6 candidates, so after calibrating the field to the target marginals
each block's 2^m states are enumerated exactly.  `solve_coupling` bisects the coupling
(at the reference block size) until the mean within-group pairwise correlation is a target.
"""

import numpy as np

from src.sampling.distributions import block_c
from src.sampling.structured_calibration import calibrate_structured_field


def block_pair_corr(h, cp):
    """Pairwise correlations (m*(m-1)/2,) of one cobuild block by exact enumeration.

    h: (m,) field; cp: coefficient on every pair.  Energy h.x + (cp/2)(K^2-K), K = count on.
    """
    m = len(h)
    X = ((np.arange(1 << m)[:, None] >> np.arange(m)) & 1).astype(float)
    K = X.sum(1)
    lw = X @ h + 0.5 * cp * (K * K - K)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    mean = w @ X
    cov = (X * w[:, None]).T @ X - np.outer(mean, mean)
    sd = np.sqrt(np.diag(cov))
    iu = np.triu_indices(m, 1)
    return (cov / np.outer(sd, sd))[iu]


def group_corr_stats(p, groups, ngen, c, ref_block):
    """(mean, min, max) of the exact within-group pair correlation at coupling c."""
    h = calibrate_structured_field("mrf_cobuild", groups, p, ngen, c, ref_block)
    r = np.concatenate([block_pair_corr(h[g], block_c(c, len(g), ref_block)) for g in groups])
    return float(r.mean()), float(r.min()), float(r.max())


def solve_coupling(p, groups, ngen, ref_block, target, lo=0.0, hi=4.0, tol=1e-4):
    """Coupling c with mean within-group correlation = target, by bisection (mean rises with c)."""
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if group_corr_stats(p, groups, ngen, mid, ref_block)[0] < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)
