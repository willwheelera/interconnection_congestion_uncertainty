"""Which ERCOT transmission constraints bound in the system lambda spike hours?

Input: data/ercot/shadow_prices_2025.parquet (SCED shadow prices, 5-min, US/Central local timestamps) and the spike-hour list
results/<case>/uc_day/winter_check/spike_node_prices_summary.csv (date, hour = local hour beginning).
Binding = ShadowPrice > 0. A constraint is keyed by (ConstraintName, ContingencyName); interface = base case contingency.
Mean shadow price is over all SCED intervals of the hour (non-binding intervals count as 0) and also over binding intervals only.

Writes results/<case>/uc_day/winter_check/spike_constraints.csv (hour x constraint) and spike_constraints_summary.csv (per hour).
Usage:  uv run python -m src.ercot.spike_constraints [--case texas2k_series25]
"""
import argparse

import pandas as pd

from src.ercot.data_paths import ERCOT_DATA

KEYS = ["ConstraintName", "ContingencyName", "FromStation", "ToStation", "FromStationkV", "ToStationkV"]


def spike_hours(path) -> pd.DataFrame:
    """Spike hours (date, hour, lam) from the summary csv."""
    return pd.read_csv(path, usecols=["date", "hour", "lam"])


def hour_rows(sp: pd.DataFrame, hours: pd.DataFrame) -> pd.DataFrame:
    """Shadow price rows falling in the listed (date, hour) pairs, with date and hour columns added."""
    t = pd.to_datetime(sp["SCEDTimestamp"])
    sp = sp.assign(date=t.dt.strftime("%Y-%m-%d"), hour=t.dt.hour)
    return sp.merge(hours[["date", "hour"]], on=["date", "hour"])


def aggregate(rows: pd.DataFrame) -> pd.DataFrame:
    """Per (date, hour, constraint, contingency): mean price over all intervals of the hour, binding count, mean over binding intervals."""
    rows = rows.assign(**{k: rows[k].fillna("") if rows[k].dtype == object or str(rows[k].dtype) == "str" else rows[k].fillna(0) for k in KEYS})
    n_int = rows.groupby(["date", "hour"])["SCEDTimestamp"].nunique().rename("n_intervals")
    rows = rows.assign(bind=rows["ShadowPrice"] > 0)
    g = rows.groupby(["date", "hour"] + KEYS)
    out = g.agg(sum_price=("ShadowPrice", "sum"), n_binding=("bind", "sum"), max_price=("ShadowPrice", "max")).reset_index()
    out = out[out["n_binding"] > 0].join(n_int, on=["date", "hour"])
    out["mean_price_hour"] = out["sum_price"] / out["n_intervals"]
    out["mean_price_binding"] = out["sum_price"] / out["n_binding"]
    out["is_interface"] = out["ContingencyName"].str.upper().str.strip() == "BASE CASE"
    return out.drop(columns="sum_price").sort_values(["date", "hour", "mean_price_hour"], ascending=[True, True, False])


def fmt(r) -> str:
    """One-line label of a constraint row."""
    kind = "IF" if r["is_interface"] else "CTG " + str(r["ContingencyName"])
    return f"{r['ConstraintName']}[{kind}] {r['mean_price_hour']:.1f}"


def summarize(agg: pd.DataFrame, hours: pd.DataFrame) -> pd.DataFrame:
    """Per hour: number of binding constraints, sum of mean shadow prices, top 3 constraints; hours with none binding are kept."""
    rows = []
    for _, h in hours.iterrows():
        a = agg[(agg["date"] == h["date"]) & (agg["hour"] == h["hour"])]
        top = a.head(3)
        rows.append({"date": h["date"], "hour": h["hour"], "lam": h["lam"], "n_binding": len(a),
                     "sum_mean_price": a["mean_price_hour"].sum(),
                     **{f"top{i + 1}": fmt(top.iloc[i]) if i < len(top) else "" for i in range(3)}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="texas2k_series25")
    d = __import__("pathlib").Path("results") / ap.parse_args().case / "uc_day" / "winter_check"
    hours = spike_hours(d / "spike_node_prices_summary.csv")
    rows = hour_rows(pd.read_parquet(ERCOT_DATA / "shadow_prices_2025.parquet"), hours)
    agg = aggregate(rows)
    agg.to_csv(d / "spike_constraints.csv", index=False)
    summarize(agg, hours).to_csv(d / "spike_constraints_summary.csv", index=False)
    print(len(hours), "hours,", len(agg), "hour x constraint rows")


if __name__ == "__main__":
    main()
