"""Were the cheap thermal MW left below HDL at spike hours held back by congestion? Compares resource-node LMPs with offers and lambda.

Units: per spike hour, the online thermal units holding the cheap (offered <= 100 $/MWh) MW unused below HDL (top units covering COVER of it,
spike_hour_limits.resource_headroom). Offer = price of the next offer block above the Base Point (the price SCED must beat to move the unit up).
Node LMP: 5-min NP6-788-CD LMPs by settlement point at the unit's resource node (Resource Name -> node via NP4-160-SG Resource_Node_to_Unit; combined-cycle trains: mean over their substation's nodes),
matched to the SCED snapshot. Unused MW with node LMP < offer: consistent with congestion holding the unit back; LMP >= offer: not explained.
Controls: the same classification with the hub HB_BUSAVG LMP, and units dispatched to HDL (Base Point at HDL, offer = block at the Base Point).

Raw downloads cached in data/ercot/spike_node_prices/ (gitignored). Writes results/<case>/uc_day/winter_check/spike_node_prices.csv and
spike_node_prices_summary.csv.
Usage:  source gridstatus_api_key.sh && uv run python -m src.ercot.spike_node_prices [--case texas2k_series25]
"""
import argparse
import io
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

from src.cases.registry import get_case
from src.ercot.data_paths import ERCOT_DATA
from src.ercot.fetch_ercot import build_client, fetch_dataset, window
from src.ercot.spike_hour_limits import PRICE, full_day, headroom, interval_lambda
from src.sweeps.offer_stack_compare import mw_below_price

CACHE = ERCOT_DATA / "spike_node_prices"
HUB = "HB_BUSAVG"
COVER = 0.9
TOL = 0.01


def lmp_below_offer(lmp: np.ndarray, offer: np.ndarray, tol: float = TOL) -> np.ndarray:
    """True where the node LMP is below the unit's offer by more than tol (price too low to move the unit up). Arrays (n,)."""
    return lmp < offer - tol


def offer_at(mw: np.ndarray, pr: np.ndarray, base: np.ndarray, strict: bool) -> np.ndarray:
    """Price of the offer block containing Base Point `base` (n,): first point with cumulative MW > base (strict) or >= base. mw, pr (n, k), NaN padded.
    NaN where no such point."""
    mwf = np.nan_to_num(mw, nan=-np.inf)
    ok = mwf > base[:, None] + 1e-6 if strict else mwf >= base[:, None] - 1e-6
    first = ok.argmax(axis=1)
    return np.where(ok.any(axis=1), pr[np.arange(len(pr)), first], np.nan)


def node_map() -> tuple[dict, dict]:
    """(Resource Name -> [resource node] dict, substation -> [resource nodes] dict) from NP4-160-SG Resource_Node_to_Unit (downloaded once)."""
    f = CACHE / "np4_160_sg.zip"
    if not f.exists():
        import gridstatus
        url = gridstatus.Ercot()._get_document(report_type_id=10008, extension=None, verbose=False).url
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_bytes(requests.get(url).content)
    z = ZipFile(f)
    m = pd.read_csv(z.open([n for n in z.namelist() if "Resource_Node_to_Unit" in n][0]))
    unit = (m["UNIT_SUBSTATION"] + "_" + m["UNIT_NAME"]).to_numpy()
    return ({u: [n] for u, n in zip(unit, m["RESOURCE_NODE"])}, m.groupby("UNIT_SUBSTATION")["RESOURCE_NODE"].unique().map(list).to_dict())


def resource_nodes(name: str, unit2node: dict, sub2nodes: dict) -> tuple[list, str]:
    """(resource nodes, method) of a Resource Name. Exact substation_unit match; else the name with a trailing _<digits> removed; else (combined-cycle
    trains have no unit row) all nodes of the substation named by its longest underscore prefix. ([], 'none') if nothing matches."""
    for key, how in ((name, "exact"), (re.sub(r"_\d+$", "", name), "stem")):
        if key in unit2node:
            return unit2node[key], how
    parts = name.split("_")
    for k in range(len(parts) - 1, 0, -1):
        if "_".join(parts[:k]) in sub2nodes:
            return sub2nodes["_".join(parts[:k])], "substation"
    return [], "none"


def node_lmp(day: str) -> pd.DataFrame:
    """5-min NP6-788-CD LMPs of a day: sced_time (naive US/Central), SettlementPoint, LMP. Reads data/ercot or the cache; fetches into the cache if missing."""
    for f in (ERCOT_DATA / f"lmp_node_zone_hub_{day}.parquet", CACHE / f"lmp_node_zone_hub_{day}.parquet"):
        if f.exists():
            d = pd.read_parquet(f)
            break
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        d = fetch_dataset(build_client(), "/np6-788-cd/lmp_node_zone_hub", "sced", *window(day, "day"))
        d.to_parquet(CACHE / f"lmp_node_zone_hub_{day}.parquet")
    return pd.DataFrame({"sced_time": pd.to_datetime(d["SCEDTimestamp"]), "SettlementPoint": d["SettlementPoint"], "LMP": d["LMP"].astype(float)})


def unit_rows(day: str) -> pd.DataFrame:
    """Online thermal resource rows of one day per SCED snapshot: bp, hdl, mw_unused (cheap MW to HDL), offer_next (block above bp), offer_bp."""
    g = full_day(day)
    g = g[g["Telemetered Resource Status"].fillna("").str.startswith("ON") & (g["HSL"] > 0) & g["SCED1 Curve-MW1"].notna()]
    n = len([c for c in g.columns if c.startswith("SCED1 Curve-MW")])
    mw = g[[f"SCED1 Curve-MW{i}" for i in range(1, n + 1)]].to_numpy(float)
    pr = g[[f"SCED1 Curve-Price{i}" for i in range(1, n + 1)]].to_numpy(float)
    hsl, hdl, bp = (g[c].to_numpy(float) for c in ("HSL", "HDL", "Base Point"))
    off = mw_below_price(mw, pr, np.full(len(g), np.inf), np.array([PRICE]))[:, 0]
    return pd.DataFrame({"sced_time": pd.DatetimeIndex(g["SCED Timestamp"]).tz_convert("US/Central").tz_localize(None),
                         "resource": g["Resource Name"].to_numpy(), "bp": bp, "hdl": hdl, "hsl": hsl, "mw_unused": headroom(off, bp, hdl),
                         "offer_next": offer_at(mw, pr, bp, True), "offer_bp": offer_at(mw, pr, bp, False)})


def select_units(u: pd.DataFrame, hour: int) -> list:
    """Units of hour `hour` (u: unit_rows) with the largest mean unused MW, enough to cover COVER of the hour's total."""
    h = u[u["sced_time"].dt.hour == hour]
    per = (h.groupby("resource")["mw_unused"].sum() / h["sced_time"].nunique()).sort_values(ascending=False)
    per = per[per > 0]
    return list(per.index[: int((per.cumsum() / per.sum() < COVER).sum()) + 1])


def hour_rows(day: str, hour: int, lam_h: float, u: pd.DataFrame, lam: pd.DataFrame, lmp: pd.DataFrame, nm: tuple) -> pd.DataFrame:
    """Unit x interval rows for one spike hour: group 'unused' (selected units, mw = unused cheap MW) and 'at_hdl' (cheap units with bp at HDL, mw = bp)."""
    h = u[u["sced_time"].dt.hour == hour].copy()
    sel = select_units(u, hour)
    h["group"] = np.where(h["resource"].isin(sel) & (h["mw_unused"] > 0), "unused",
                          np.where((h["bp"] >= h["hdl"] - 1) & (h["offer_bp"] <= PRICE), "at_hdl", ""))
    h = h[h["group"] != ""]
    h["mw"] = np.where(h["group"] == "unused", h["mw_unused"], h["bp"])
    h["offer"] = np.where(h["group"] == "unused", h["offer_next"], h["offer_bp"])
    mp = [resource_nodes(r, *nm) for r in h["resource"]]
    h["node"], h["map_method"] = [";".join(m[0]) for m in mp], [m[1] for m in mp]
    h = pd.merge_asof(h.sort_values("sced_time"), lam, on="sced_time", direction="nearest", tolerance=pd.Timedelta("3min"))
    piv = lmp.pivot_table(index="sced_time", columns="SettlementPoint", values="LMP")
    t = piv.index[piv.index.get_indexer(h["sced_time"], method="nearest")]
    h["lmp_hub"] = piv[HUB].reindex(t).to_numpy()
    h["lmp_node"] = [piv.loc[tt, [c for c in n.split(";") if c in piv.columns]].mean() if n else np.nan for tt, n in zip(t, h["node"])]
    h.insert(0, "hour_lambda", lam_h)
    h.insert(0, "hour", hour)
    h.insert(0, "date", day)
    return h


def summarize(rows: pd.DataFrame, total_unused: pd.Series) -> pd.DataFrame:
    """Per date/hour: mean unused MW per interval (selected units) mapped and total, split by node LMP vs offer, and the same split with the hub price;
    median lam - node LMP (unused rows) and share of at_hdl rows with node LMP < offer."""
    out = []
    for (d, hr), g in rows.groupby(["date", "hour"]):
        n_int = g["sced_time"].nunique()
        un = g[g["group"] == "unused"]
        m = un.dropna(subset=["lmp_node"])
        below = lmp_below_offer(m["lmp_node"].to_numpy(), m["offer"].to_numpy())
        hb = lmp_below_offer(un["lmp_hub"].to_numpy(), un["offer"].to_numpy())
        ctl = g[g["group"] == "at_hdl"].dropna(subset=["lmp_node"])
        out.append({"date": d, "hour": hr, "lam": g["hour_lambda"].iloc[0], "mw_all_units": total_unused[(d, hr)], "mw_selected": un["mw"].sum() / n_int,
                    "mw_mapped": m["mw"].sum() / n_int, "mw_node_below_offer": m["mw"][below].sum() / n_int,
                    "mw_node_above_offer": m["mw"][~below].sum() / n_int, "mw_hub_below_offer": un["mw"][hb].sum() / n_int,
                    "median_lam_minus_node": (m["lam"] - m["lmp_node"]).median(), "median_lam_minus_hub": (un["lam"] - un["lmp_hub"]).median(),
                    "atHDL_share_node_below_offer": lmp_below_offer(ctl["lmp_node"].to_numpy(), ctl["offer"].to_numpy()).mean(),
                    "atHDL_median_lam_minus_node": (ctl["lam"] - ctl["lmp_node"]).median()})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="texas2k_series25")
    d = get_case(ap.parse_args().case).results_dir / "uc_day" / "winter_check"
    sp = pd.read_csv(d / "spike_hours.csv")
    nm, parts, tot = node_map(), [], {}
    for day, g in sp.groupby("date"):
        u, lam, lmp = unit_rows(day), interval_lambda(day), node_lmp(day)
        for hr, lh in zip(g["hour"], g["system_lambda"]):
            parts.append(hour_rows(day, hr, lh, u, lam, lmp, nm))
            hu = u[u["sced_time"].dt.hour == hr]
            tot[(day, hr)] = hu["mw_unused"].sum() / hu["sced_time"].nunique()
    rows = pd.concat(parts)
    rows.to_csv(d / "spike_node_prices.csv", index=False)
    s = summarize(rows, pd.Series(tot))
    s.to_csv(d / "spike_node_prices_summary.csv", index=False)
    print(s.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
