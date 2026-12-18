import os

import pandas as pd

from src.sweeps.cache_files import cache_files, iter_frames
from src.sweeps.merge_parts import main as merge_main


def write_parts(folder):
    folder.mkdir(parents=True)
    frames = [pd.DataFrame({"round": [i, i], "id": [2 * i, 2 * i + 1], "mu": [i + .5, 2.0]})
              for i in range(3)]
    for i, f in enumerate(frames):
        f.to_parquet(folder / f"part_{i:08d}.parquet")
    return pd.concat(frames, ignore_index=True)


def run_merge(monkeypatch, root, capsys):
    monkeypatch.setattr("sys.argv", ["merge", str(root)])
    merge_main()
    return capsys.readouterr().out


def test_merge_roundtrip(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "mcmc" / "law" / "duals"
    expect = write_parts(folder)
    out = run_merge(monkeypatch, tmp_path, capsys)
    assert "rows=6" in out
    merged = folder.with_suffix(".parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(merged), expect)
    assert len(list(folder.glob("part_*.parquet"))) == 3
    assert "up to date" in run_merge(monkeypatch, tmp_path, capsys)
    assert cache_files(folder) == sorted(folder.glob("part_*.parquet"))
    for p in folder.glob("part_*.parquet"):
        p.unlink()
    folder.rmdir()
    assert cache_files(folder) == [merged]
    got = pd.concat(iter_frames(folder, rounds=2), ignore_index=True)
    pd.testing.assert_frame_equal(got, expect[expect["round"] < 2].reset_index(drop=True))
