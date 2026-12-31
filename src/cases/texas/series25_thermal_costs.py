"""ERCOT-calibrated thermal costs for texas2k_series25 (gas, coal, diesel units).

Each unit is matched by quantile to the ERCOT 2025 SCED offers of its fuel group and size bin
(data/ercot/thermal_offer_stats.parquet, one disclosure day per month): within a (fuel, size bin)
the units are ranked by their own source marginal cost at 75% of p_max, and a unit at quantile q
gets the q-quantile of each ERCOT offer statistic.  The case's relative order is kept; ERCOT sets
the level and spread.  Units get a piecewise-linear cost (marginal price at 25/50/75/100% of p_max,
Min Gen Cost x p_min at p_min), start-up cost (hot offer $/MW x p_max) and min up/down times.
Nuclear: source costs kept, Xu et al. 2017 Table 3 start-up (1000 $/MW), 24 h min up/down.
Other fuels are untouched.
"""
import numpy as np
import pandas as pd

from src.paths import REPO_ROOT

STATS = REPO_ROOT / "data" / "ercot" / "thermal_offer_stats.parquet"
FRACTIONS = np.array([0.25, 0.5, 0.75, 1.0])
PRICE_COLS = ["p25", "p50", "p75", "p100"]
ATTRS = PRICE_COLS + ["start_hot_per_mw", "min_gen_cost"]
SIZE_EDGES = (100.0, 300.0)     # MW; bins <100, 100-300, >300 (ERCOT gas HSL median 66, coal 577)
MIN_BIN_RESOURCES = 5           # fewer ERCOT resources in a bin: pool the fuel's bins
ERCOT_FUEL = {"ng": "gas", "coal": "coal", "dfo": "dfo"}
NUCLEAR_START_PER_MW = 1000.0


def size_bin(pmax: np.ndarray) -> np.ndarray:
    """Size bin index (0, 1, 2) of p_max (n,) in MW."""
    return np.searchsorted(SIZE_EDGES, pmax, side="right")


def marginal_cost_at(values: dict, x: float) -> float:
    """d/dx of the polynomial cost (keys '0'..'3') at output x MW."""
    return sum(i * float(values.get(str(i), 0.0)) * x ** (i - 1) for i in (1, 2, 3))


def quantile_of_rank(key: np.ndarray) -> np.ndarray:
    """Quantile (n,) in (0, 1) of each entry of key (n,) by rank (ties broken by position)."""
    r = np.empty(len(key))
    r[np.argsort(key, kind="stable")] = np.arange(len(key))
    return (r + 0.5) / len(key)


def ercot_stats(month: int) -> pd.DataFrame:
    """ERCOT thermal resource statistics for the disclosure day in `month` (1-12)."""
    s = pd.read_parquet(STATS)
    return s[pd.to_datetime(s["day"]).dt.month == month].copy()


def map_group(units: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    """ERCOT offer statistics (rows aligned to `units`) at each unit's cost-rank quantile; `pool` is the ERCOT resources of the group."""
    q = quantile_of_rank(units["mc75_before"].to_numpy())
    out = {}
    for a in ATTRS:
        v = pool[a].dropna().to_numpy()
        out[a] = np.quantile(v, q)
    out["quantile"] = q
    return pd.DataFrame(out, index=units.index)


def thermal_cost_table(gens: dict, month: int) -> pd.DataFrame:
    """One row per mapped gas/coal/dfo generator key: pmax, pmin, fuel, size bin, mc75_before, ERCOT offer attributes, quantile."""
    rows = [(k, g["fuel"], g["p_max"], g["p_min"], marginal_cost_at(g["p_cost"]["values"], 0.75 * g["p_max"]))
            for k, g in gens.items() if g.get("fuel") in ERCOT_FUEL]
    u = pd.DataFrame(rows, columns=["key", "fuel", "pmax", "pmin", "mc75_before"]).set_index("key")
    u["bin"] = np.where(u["fuel"] == "dfo", 0, size_bin(u["pmax"].to_numpy()))
    st = ercot_stats(month)
    parts = []
    for (fuel, b), grp in u.groupby(["fuel", "bin"]):
        pool = st[st["fuel"] == ERCOT_FUEL[fuel]]
        if fuel != "dfo":
            in_bin = pool[size_bin(pool["hsl"].to_numpy()) == b]
            pool = in_bin if len(in_bin) >= MIN_BIN_RESOURCES else pool
        parts.append(grp.join(map_group(grp, pool)))
    return pd.concat(parts).loc[u.index]


def piecewise_points(pmin: np.ndarray, pmax: np.ndarray, prices: np.ndarray, min_gen: np.ndarray):
    """(x, cost) arrays (n, 5): breakpoints p_min, then 25/50/75/100% of p_max clipped to >= p_min, and cost with Min Gen Cost x p_min at p_min."""
    x = np.maximum(pmax[:, None] * np.concatenate([[0.0], FRACTIONS])[None, :], pmin[:, None])
    cost = min_gen[:, None] * pmin[:, None] + np.concatenate(
        [np.zeros((len(pmin), 1)), np.cumsum(prices * np.diff(x, axis=1), axis=1)], axis=1)
    return x, cost


def min_times(fuel: np.ndarray, pmax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(min up h, min down h) from Xu et al. 2017 Table 3 ranges by size, at least 1 h (hourly model).

    Gas/dfo: up 1 h (2 h above 300 MW), down 1 h.  Coal: 4 h below 300 MW, 8 h to 600 MW, 12 h above."""
    coal = np.where(pmax < 300, 4, np.where(pmax < 600, 8, 12))
    up = np.where(fuel == "coal", coal, np.where(pmax > 300, 2, 1))
    down = np.where(fuel == "coal", coal, 1)
    return up, down


def apply_ercot_thermal_costs(gens: dict, month: int) -> None:
    """Edit generator dicts in place: cost curve, start-up cost, min up/down, initial status marker for ERCOT-mapped units and nuclear."""
    t = thermal_cost_table(gens, month)
    pmin, pmax = t["pmin"].to_numpy(), t["pmax"].to_numpy()
    x, c = piecewise_points(pmin, pmax, t[PRICE_COLS].to_numpy(), t["min_gen_cost"].to_numpy())
    up, down = min_times(t["fuel"].to_numpy(), pmax)
    for i, k in enumerate(t.index):
        g = gens[k]
        if pmax[i] - pmin[i] < 1e-6:
            g["p_cost"] = {"data_type": "cost_curve", "cost_curve_type": "polynomial",
                           "values": {"0": 0.0, "1": float(t["min_gen_cost"].iloc[i])}}
        else:
            keep = np.concatenate([[True], np.diff(x[i]) > 1e-9])
            g["p_cost"] = {"data_type": "cost_curve", "cost_curve_type": "piecewise",
                           "values": [(float(a), float(b)) for a, b in zip(x[i][keep], c[i][keep])]}
        g.update(ercot_costs=True, min_up_time=int(up[i]), min_down_time=int(down[i]),
                 startup_cost=[[int(down[i]), float(t["start_hot_per_mw"].iloc[i] * pmax[i])]],
                 initial_on=bool(t["quantile"].iloc[i] < 0.5 or t["fuel"].iloc[i] == "coal"))
    for g in gens.values():
        if g.get("fuel") == "nuclear":
            g.update(ercot_costs=True, min_up_time=24, min_down_time=24, initial_on=True,
                     startup_cost=[[24, NUCLEAR_START_PER_MW * g["p_max"]]])
