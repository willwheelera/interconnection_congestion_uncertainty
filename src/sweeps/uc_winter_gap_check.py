"""Post-process the winter-gap variants (A: uc_day outputs; B: <date>_B_* outputs, coal scaled to ERCOT online HSL).

Writes results/texas2k_series25/uc_day/winter_check/{hourly.csv (long: date, variant, hour, lam, system_lambda, headroom columns),
spike_offers.csv (per day: ERCOT gas offer at 100% HSL, spike vs other hours)}.

Usage:  uv run python -m src.sweeps.uc_winter_gap_check
"""
import numpy as np
import pandas as pd

from src.ercot.thermal_offer_costs import FUEL_GROUP, interval_prices, thermal_day
from src.paths import REPO_ROOT
from src.sweeps.uc_day_supply_compare import model_day

UC = REPO_ROOT / "results" / "texas2k_series25" / "uc_day"
DATES = ["2025-01-15", "2025-02-19", "2025-11-19", "2025-08-20"]
VARIANTS = {"A": "", "B": "_B"}
SPIKE = 100.0


def variant_hourly(date: str, variant: str, ref: pd.DataFrame) -> pd.DataFrame:
    """(24, k) rows for one day and variant: model lam, system lambda, model and ERCOT thermal headroom (MW), model coal pmax."""
    tag = VARIANTS[variant]
    m = model_day(UC / f"{date}{tag}_supply.csv")
    lam = pd.read_csv(UC / f"{date}{tag}_lam_commit.csv").set_index("hour")["lam"]
    r = ref[ref["date"] == date].set_index("hour")
    return pd.DataFrame({"date": date, "variant": variant, "hour": m.index, "lam": lam.reindex(m.index).to_numpy(),
                         "system_lambda": r["system_lambda"].reindex(m.index).to_numpy(),
                         "headroom_model_mw": m["headroom_model"].to_numpy(),
                         "headroom_ercot_mw": (r["hsl_online_ercot_thermal"] - r["out_ercot_thermal"]).reindex(m.index).to_numpy(),
                         "pmax_model_coal": m["pmax_model_coal"].to_numpy(),
                         "pmax_model_thermal": m["pmax_model_thermal"].to_numpy()})


def gas_offers(date: str) -> pd.DataFrame:
    """Per SCED interval and online gas resource: hour and offer price at 100% of HSL (rows of the thermal cache align with the supply cache)."""
    t = thermal_day(date)
    s = pd.read_parquet(REPO_ROOT / "data" / "ercot" / "sced_supply" / f"{date}.parquet")
    s = s[s["Resource Type"].isin(FUEL_GROUP)]
    assert (t["Resource Name"].to_numpy() == s["Resource Name"].to_numpy()).all()
    ok = (t["Resource Type"].map(FUEL_GROUP) == "gas").to_numpy() & s["Telemetered Resource Status"].fillna("").str.startswith("ON").to_numpy() \
        & (t["HSL"].to_numpy() > 0) & t["SCED1 Curve-MW1"].notna().to_numpy()
    tt = t[ok]
    return pd.DataFrame({"hour": pd.DatetimeIndex(s.loc[s.index[ok], "Interval Start"]).hour,
                         "p100": interval_prices(tt)["p100"].to_numpy()})


def spike_offer_table(date: str, hourly: pd.DataFrame) -> dict:
    """Median ERCOT online-gas offer at 100% HSL in hours with system lambda > SPIKE vs other hours; plus hourly median column."""
    o = gas_offers(date)
    h = hourly[hourly.variant == "A"].set_index("hour")
    spike = h.index[h["system_lambda"] > SPIKE]
    is_sp = o["hour"].isin(spike)
    return {"date": date, "n_spike_hours": len(spike), "p100_median_spike": o.loc[is_sp, "p100"].median(),
            "p100_median_other": o.loc[~is_sp, "p100"].median(),
            "p100_p90_spike": o.loc[is_sp, "p100"].quantile(0.9), "p100_p90_other": o.loc[~is_sp, "p100"].quantile(0.9),
            "frac_ge1000_spike": (o.loc[is_sp, "p100"] >= 1000).mean(), "frac_ge1000_other": (o.loc[~is_sp, "p100"] >= 1000).mean(),
            "p100_median_by_hour": o.groupby("hour")["p100"].median()}


def main() -> None:
    ref = pd.read_csv(UC / "supply_compare_288.csv")
    out = UC / "winter_check"
    out.mkdir(exist_ok=True)
    hourly = pd.concat([variant_hourly(d, v, ref) for d in DATES for v in VARIANTS], ignore_index=True)
    tabs = [spike_offer_table(d, hourly[hourly.date == d]) for d in DATES]
    by_hour = pd.concat([t.pop("p100_median_by_hour").rename(t["date"]) for t in tabs], axis=1)
    hourly["ercot_gas_p100_median"] = [by_hour.loc[h, d] for h, d in zip(hourly["hour"], hourly["date"])]
    hourly.to_csv(out / "hourly.csv", index=False)
    pd.DataFrame(tabs).to_csv(out / "spike_offers.csv", index=False)
    g = hourly.groupby(["date", "variant"])
    summ = pd.DataFrame({"med_gap": g.apply(lambda x: (x.lam - x.system_lambda).median()), "model_max": g.lam.max(),
                         "system_max": g.system_lambda.max(), "n_model_gt100": g.lam.apply(lambda x: (x > SPIKE).sum()),
                         "n_ercot_gt100": g.system_lambda.apply(lambda x: (x > SPIKE).sum())})
    summ.round(1).to_csv(out / "summary.csv")
    print(summ.round(1).to_string())
    sp = hourly[(hourly.variant == "A") & (hourly.system_lambda > SPIKE)][["date", "hour", "system_lambda", "headroom_ercot_mw", "ercot_gas_p100_median"]]
    sp = sp.merge(hourly[hourly.variant == "A"][["date", "hour", "headroom_model_mw"]].rename(columns={"headroom_model_mw": "hr_A"}), on=["date", "hour"])
    sp = sp.merge(hourly[hourly.variant == "B"][["date", "hour", "headroom_model_mw"]].rename(columns={"headroom_model_mw": "hr_B"}), on=["date", "hour"])
    sp.round(1).to_csv(out / "spike_hours.csv", index=False)
    print(sp.round(1).to_string(index=False))
    print(pd.DataFrame(tabs).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
