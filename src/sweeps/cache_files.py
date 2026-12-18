"""Read a merged `<folder>.parquet` (made by sweeps.merge_parts from the part_*.parquet chunks)."""

import pyarrow.parquet as pq


def cache_files(folder):
    """[<folder>.parquet]; error if it has not been merged (parts are not read)."""
    merged = folder.with_suffix(".parquet")
    if not merged.exists():
        raise FileNotFoundError(f"{merged} missing: run src.sweeps.merge_parts {folder.parent}")
    return [merged]


def iter_frames(folder, columns=None, rounds=None):
    """Yield DataFrames, one per row group of the merged file (one per original part).

    columns: must include "round" when `rounds` is given; rows with round >= rounds are dropped.
    """
    pf = pq.ParquetFile(cache_files(folder)[0])
    for i in range(pf.num_row_groups):
        d = pf.read_row_group(i, columns=columns).to_pandas()
        yield d if rounds is None else d[d["round"] < rounds]
