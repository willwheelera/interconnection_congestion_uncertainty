"""Overlap vs distance scatter, one panel per case.

    MPLBACKEND=Agg uv run python -m src.dependence.plot_pair_overlap --out PATH.png
Reads results/<case>/pair_overlap.parquet (from pair_overlap.py).
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from src.cases.registry import get_case

CASES = ("activsg2000_v12_lev3a3", "activsg2000_v12_levfull")


def plot(cases, out):
    fig, axes = plt.subplots(1, len(cases), figsize=(3, 1.8), sharey=True)
    for ax, name in zip(axes, cases):
        df = pd.read_parquet(get_case(name).results_dir / "pair_overlap.parquet")
        for flag, color, label in ((False, "tab:gray", "other"), (True, "tab:red", "same group")):
            d = df[df.same_group == flag]
            ax.scatter(d.distance_km, d.overlap_cos, s=3 if len(df) > 1000 else 8, alpha=0.4,
                       color=color, label=label, linewidths=0)
        ax.tick_params(labelsize=6)
    axes[0].legend(fontsize=6, markerscale=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", nargs="+", default=CASES)
    args = ap.parse_args()
    plot(args.cases, args.out)
    plt.show()


if __name__ == "__main__":
    main()
