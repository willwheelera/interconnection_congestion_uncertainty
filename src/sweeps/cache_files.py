"""Locate and read a parts folder (part_*.parquet) or its merged `<folder>.parquet`."""

import pandas as pd
import pyarrow.parquet as pq


def cache_files(folder):
    """Sorted part files of `folder` if it has any, else [<folder>.parquet]; error if neither."""
    parts = sorted(folder.glob("part_*.parquet")) if folder.is_dir() else []
    if parts:
        return parts
    merged = folder.with_suffix(".parquet")
    if merged.exists():
        return [merged]
    raise FileNotFoundError(f"no part_*.parquet in {folder} and no {merged}")


def iter_frames(folder, columns=None, rounds=None):
    """Yield DataFrames, one per part file (or per row group of a merged file).

    A merged file keeps one row group per original part, so chunk boundaries match.
    rounds: keep only rounds < rounds (mcmc folders; part_i holds round i).
    """
    for path in cache_files(folder):
        if rounds is not None and path.name.startswith("part_") and int(path.stem[5:]) >= rounds:
            continue
        if path.name.startswith("part_"):
            chunks = [pd.read_parquet(path, columns=columns)]
        else:
            pf = pq.ParquetFile(path)
            chunks = (pf.read_row_group(i, columns=columns).to_pandas()
                      for i in range(pf.num_row_groups))
        for d in chunks:
            yield d if rounds is None else d[d["round"] < rounds]
