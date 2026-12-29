"""Hours needed to estimate annual-average congestion price: uniform vs importance sampling of hours."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20250101
SIZES = (50, 100, 200, 500, 1000, 2000)


def dense_mu(mu_df, hours, configs):
    """Sparse long (hour, config, constraint, mu) -> (H, K, C) array and constraint names."""
    cons = np.sort(mu_df["constraint"].unique())
    h = pd.Index(hours).get_indexer(mu_df["hour"])
    k = pd.Index(configs).get_indexer(mu_df["config"])
    c = pd.Index(cons).get_indexer(mu_df["constraint"])
    out = np.zeros((len(hours), len(configs), len(cons)), np.float32)
    out[h, k, c] = mu_df["mu"].to_numpy()
    return out, cons


def material_mask(mu, thresh=5.0):
    """mu (H,K,C) -> bool (C,): max_k A_c > thresh or sd_k A_c > thresh (A = mean over hours)."""
    A = mu.mean(0)
    return (np.abs(A).max(0) > thresh) | (A.std(0, ddof=1) > thresh)


def scores(mu):
    """mu (H,K,C) -> (H,K) leave-one-config-out score; column k uses the other K-1 configs."""
    S = np.sqrt((mu.astype(np.float64) ** 2).mean((0, 1)))
    z2 = (mu / np.where(S > 0, S, 1.0)) ** 2
    q = z2.sum(2)
    K = mu.shape[1]
    return np.sqrt((q.sum(1, keepdims=True) - q) / (K - 1))


def capped_probs(s, n, floor=0.01):
    """Scores (H,) -> inclusion probs proportional to s + floor*mean(s), capped at 1, summing to n."""
    w = s + floor * s.mean()
    pi = np.zeros_like(w)
    cert = np.zeros(len(w), bool)
    for _ in range(len(w)):
        rest = n - cert.sum()
        pi = np.where(cert, 1.0, w * rest / w[~cert].sum())
        new = pi > 1.0
        if not new.any():
            break
        cert |= new
    return np.minimum(pi, 1.0)


def uniform_masks(H, n, R, rng):
    """(R,H) float32 masks with exactly n ones per row."""
    idx = np.argsort(rng.random((R, H)), axis=1)[:, :n]
    m = np.zeros((R, H), np.float32)
    np.put_along_axis(m, idx, 1.0, axis=1)
    return m


def estimate_uniform(mu, n, R, rng):
    """mu (H,K,C) -> estimates (R,K,C) from one common uniform sample per replication."""
    H, K, C = mu.shape
    m = uniform_masks(H, n, R, rng)
    return (m @ mu.reshape(H, K * C)).reshape(R, K, C) / n


def estimate_is(mu, n, R, rng, floor=0.01):
    """Poisson/Horvitz-Thompson; sample for config k uses score from other configs.
    Returns estimates (R,K,C) and number of certainty hours per config (K,)."""
    H, K, C = mu.shape
    sc = scores(mu)
    est = np.zeros((R, K, C))
    ncert = np.zeros(K, int)
    for k in range(K):
        pi = capped_probs(sc[:, k], n, floor)
        ncert[k] = (pi >= 1.0).sum()
        take = rng.random((R, H)) < pi
        est[:, k, :] = ((take / pi).astype(np.float32) @ mu[:, k, :]) / H
    return est, ncert


def error_stats(est, A):
    """est (R,K,C), A (K,C) -> per-constraint dict of RMS error ($), relative, and across-config sd error (relative)."""
    err = est - A[None]
    rms = np.sqrt((err ** 2).mean((0, 1)))
    amax = np.abs(A).max(0)
    sd_true = A.std(0, ddof=1)
    sd_err = np.sqrt(((est.std(1, ddof=1) - sd_true[None]) ** 2).mean(0))
    return rms, rms / amax, sd_err / np.where(sd_true > 0, sd_true, np.nan)


def run(mu, cons, sizes, R, seed):
    """Returns long DataFrame of error statistics and a certainty-hours table."""
    rng = np.random.default_rng(seed)
    A = mu.mean(0)
    rows, cert = [], []
    for n in sizes:
        est_u = np.concatenate([estimate_uniform(mu, n, 100, rng) for _ in range(R // 100)])
        est_i, nc = estimate_is(mu, n, R, rng)
        cert.append((n, nc.mean(), nc.min(), nc.max()))
        for name, est in (("uniform", est_u), ("importance", est_i)):
            r, rr, sd = error_stats(est, A)
            rows.append(pd.DataFrame({"constraint": cons, "design": name, "n": n, "rms_usd": r,
                                      "rms_rel": rr, "sd_rel_err": sd, "A_max": np.abs(A).max(0)}))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(cert, columns=["n", "cert_mean", "cert_min", "cert_max"])


def summarize(df, cert, thresh=20.0):
    """Print median/worst RMS by n and design, n reaching worst-case thresh, efficiency."""
    g = df.groupby(["n", "design"])["rms_usd"].agg(median="median", worst="max").unstack()
    print(g.round(2).to_string())
    print(cert.round(1).to_string(index=False))
    ns = g.index.to_numpy()
    for d in ("uniform", "importance"):
        ok = ns[g[("worst", d)].to_numpy() <= thresh]
        print(d, "first n with worst RMS <=", thresh, ":", ok.min() if len(ok) else "none in grid")
    for n in ns:
        target = g.loc[n, ("median", "importance")]
        un = np.interp(target, g[("median", "uniform")].to_numpy()[::-1], ns[::-1].astype(float))
        print(f"n_imp={n}: median {target:.2f}, uniform n for same median ~ {un:.0f}, efficiency {un / n:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/activsg2000_v12_lev20g/hour_screen_2025_full")
    ap.add_argument("--reps", type=int, default=500)
    a = ap.parse_args()
    d = Path(a.dir)
    sol = pd.read_parquet(d / "solve_cache.parquet", columns=["hour", "config"])
    hours = np.sort(sol["hour"].unique())
    configs = list(sol["config"].unique())
    mu_df = pd.read_parquet(d / "mu_cache.parquet")
    mu, cons = dense_mu(mu_df, hours, configs)
    keep = material_mask(mu)
    print("H", len(hours), "configs", configs, "constraints", len(cons), "material", keep.sum())
    df, cert = run(mu[:, :, keep], cons[keep], SIZES, a.reps, SEED)
    out = d / "analysis" / "hour_sampling.csv"
    df.to_csv(out, index=False)
    summarize(df, cert)


if __name__ == "__main__":
    main()
