"""Merge each folder of part_*.parquet chunks into one `<folder>.parquet` beside it.

Parts are streamed one at a time (one row group per part) and never deleted.

Usage:
    uv run python -m src.sweeps.merge_parts results/<case> [results/<case>/mcmc/<law> ...]
    uv run python -m src.sweeps.merge_parts --case <case> [subdir ...]   (cluster jobs;
        subdirs relative to the case's results folder, default the whole folder)
"""

import argparse
import time
from pathlib import Path

import pyarrow.parquet as pq

from src.cases import registry


def parts_folders(root):
    """Every directory under `root` (inclusive) that directly holds part_*.parquet files."""
    root = Path(root)
    return sorted({p.parent for p in root.rglob("part_*.parquet")})


def is_up_to_date(folder, parts):
    """True if the merged file exists and is newer than every part."""
    merged = folder.with_suffix(".parquet")
    return merged.exists() and merged.stat().st_mtime > max(p.stat().st_mtime for p in parts)


def merge_folder(folder):
    """Stream the sorted parts of `folder` into `<folder>.parquet`; returns (rows, bytes)."""
    parts = sorted(folder.glob("part_*.parquet"))
    merged = folder.with_suffix(".parquet")
    tmp = merged.with_name(merged.name + ".tmp")
    schema = pq.ParquetFile(parts[0]).schema_arrow
    total = 0
    with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
        for p in parts:
            t = pq.read_table(p)
            if t.schema != schema:
                t = t.select(schema.names).cast(schema)
            writer.write_table(t, row_group_size=max(t.num_rows, 1))
            total += t.num_rows
    expect = sum(pq.ParquetFile(p).metadata.num_rows for p in parts)
    if pq.ParquetFile(tmp).metadata.num_rows != expect or total != expect:
        tmp.unlink()
        raise RuntimeError(f"row count mismatch merging {folder}")
    tmp.replace(merged)
    return expect, merged.stat().st_size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", nargs="*", help="directories searched recursively for parts folders")
    parser.add_argument("--case", help="registered case; dirs are then relative to its results folder")
    args = parser.parse_args()
    roots = args.dirs
    if args.case:
        base = registry.get(args.case).results_dir
        roots = [base / d for d in args.dirs] or [base]
    for root in roots:
        for folder in parts_folders(root):
            parts = sorted(folder.glob("part_*.parquet"))
            if is_up_to_date(folder, parts):
                print(f"{folder}: up to date")
                continue
            t0 = time.time()
            rows, size = merge_folder(folder)
            print(f"{folder}: rows={rows}  {size / 1e6:.1f} MB  {time.time() - t0:.1f} s  "
                  f"({len(parts)} parts kept)")


if __name__ == "__main__":
    main()
