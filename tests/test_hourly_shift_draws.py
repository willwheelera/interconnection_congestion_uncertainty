import json

import numpy as np
import pandas as pd

from src.sweeps.hourly_shift_draws import load_Y, run, subset_hours


def synthetic(P=5, n=600, hours=("h0", "h1", "h2", "h3")):
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, (n, P)).astype(np.int8)
    w = np.array([1.0, 2.0, -1.0, 0.5, 0.0])
    a = np.linspace(-1, 1, len(hours))
    rows = [(h, d, "c0", float(300 * np.clip(a[i] + bits[d] @ w, 0, 2)))
            for i, h in enumerate(hours) for d in range(n)]
    return bits, hours, pd.DataFrame(rows, columns=["hour", "draw", "constraint", "mu"])


def test_load_and_fit(tmp_path):
    bits, hours, df = synthetic()
    df = df[df["mu"] != 0]
    (tmp_path / "mu_cache").mkdir()
    df.to_parquet(tmp_path / "mu_cache" / "part_00000000.parquet")
    df.to_parquet(tmp_path / "mu_cache.parquet")
    np.save(tmp_path / "draws.npy", bits)
    (tmp_path / "meta.json").write_text(json.dumps({"hours": list(hours)}))
    Y, hs, cons, b = load_Y(tmp_path)
    assert Y.shape == (4, 1, 600) and cons == ["c0"] and b.shape == (600, 5)
    first = df.iloc[0]
    assert Y[hs.index(first["hour"]), 0, int(first["draw"])] == np.float32(first["mu"])
    out = run(Y, cons, b, Hs=(2, 4), ms=(25,), seeds=range(2))
    assert set(out["H"]) == {2, 4} and (out["ratio"] < 0.5).all()


def test_subset_hours():
    assert list(subset_hours(4, 50, 0)) == [0, 1, 2, 3]
    s = subset_hours(50, 8, 3)
    assert len(set(s)) == 8 and (np.diff(s) > 0).all()
