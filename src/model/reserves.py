"""ERCOT-style up-reserve requirement for the EGRET unit commitment (added to a built model before it is solved).

Per hour t (requirement in MW from ERCOT's DAM AS plan: RegUp, RRS, ECRS, Non-Spin):
  online:  sum_g r[g,t] + sum_s r[s,t]                          >= RegUp + RRS + ECRS
  total:   the same + sum over quick-start units of Pmax*(1-u)  >= RegUp + RRS + ECRS + NonSpin
Thermal unit reserve r[g,t] <= MaximumPowerAvailable - p (EGRET's startup, shutdown, and ramp limited available power) and r[g,t] <= (ramp_up_60min/6)*u (10-minute ramp).
Storage reserve r[s,t] <= max discharge - discharge + charge and r[s,t] <= (soc - min soc)*energy capacity*discharge efficiency (end of hour t).
Each of the two requirements has a nonnegative shortage slack (MW) priced at SHORTAGE_COST in the objective.
The model must have system "reserve_requirement" (zeros are fine) so that EGRET builds MaximumPowerAvailable as a variable-based expression.
Reg-Down is not modeled: it does not hold back up capacity.  Quick-start offline capacity stands in for ERCOT's offline Non-Spin.
Power is per unit inside the model; the requirement is given in MW and divided by baseMVA.  The dual of each constraint is in $/MW-h.
"""
import numpy as np
import pandas as pd
import pyomo.environ as pyo

from src.ercot.data_paths import ERCOT_DATA
from src.model.relief import GENFUEL_GROUP

QUICK_START_MAX_MW = 100.0   # gas units below this size: combustion turbines and engines (84% engines by MW among ERCOT gas resources of this size)
SHORTAGE_COST = 5000.0   # $/MWh of reserve shortage: ERCOT's 2025 system-wide offer cap
PLAN = ERCOT_DATA / "as_plan" / "as_plan_2025.csv"


def quick_start_units(gens: dict) -> list[str]:
    """Names of generators that count as quick-start: natural gas (src_fuel 'ng') with p_max below QUICK_START_MAX_MW."""
    return [k for k, g in gens.items() if g.get("src_fuel") == "ng" and float(np.max(g["p_max"])) < QUICK_START_MAX_MW]


def requirement_mw(date: str, T: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """(online, total) requirement (T,) MW for hours 0..T-1 of date from the cached ERCOT AS plan."""
    p = pd.read_csv(PLAN)
    p = p[p.date == date].sort_values("hour")
    assert len(p) == T, f"AS plan has {len(p)} hours for {date}, need {T}"
    online = (p.REGUP + p.RRS + p.ECRS).to_numpy()
    return online, online + p.NSPIN.to_numpy()


def eligible_thermal(m, md) -> list[str]:
    """Thermal generators of model m that can hold reserve: not wind/solar groups, not relief generators."""
    gens = md.data["elements"]["generator"]
    return [g for g in m.ThermalGenerators if not g.startswith("lostload_") and gens[g].get("fuel_group") not in GENFUEL_GROUP.values()]


def add_reserves(m, md, online_mw: np.ndarray, total_mw: np.ndarray, quick: list[str]) -> None:
    """Add reserve variables m.ReserveThermal[g,t], m.ReserveStorage[s,t] and constraints m.ReserveOnline[t], m.ReserveTotal[t] to m.

    online_mw, total_mw: (T,) requirement in MW.  quick: generator names whose offline capacity counts toward the total."""
    base = md.data["system"]["baseMVA"]
    assert "reserve_requirement" in md.data["system"], "set system reserve_requirement (zeros) before building the model"
    elig = eligible_thermal(m, md)
    m._reserve_quick = list(quick)
    periods = list(m.TimePeriods)
    m.ReserveThermalSet = pyo.Set(initialize=[(g, t) for g in elig for t in periods], dimen=2)
    m.ReserveThermal = pyo.Var(m.ReserveThermalSet, within=pyo.NonNegativeReals)
    m.ReserveStorageSet = pyo.Set(initialize=[(s, t) for s in m.Storage for t in periods], dimen=2)
    m.ReserveStorage = pyo.Var(m.ReserveStorageSet, within=pyo.NonNegativeReals)
    m.ReserveThermalCap = pyo.Constraint(m.ReserveThermalSet, rule=lambda m, g, t: m.ReserveThermal[g, t] <= m.MaximumPowerAvailable[g, t] - m.PowerGenerated[g, t])
    m.ReserveThermalRamp = pyo.Constraint(m.ReserveThermalSet, rule=lambda m, g, t: m.ReserveThermal[g, t] <= m.NominalRampUpLimit[g] / 6.0 * m.UnitOn[g, t])
    m.ReserveStorageCap = pyo.Constraint(m.ReserveStorageSet, rule=lambda m, s, t: m.ReserveStorage[s, t] <= m.MaximumPowerOutputStorage[s] - m.PowerOutputStorage[s, t] + m.PowerInputStorage[s, t])
    m.ReserveStorageSoc = pyo.Constraint(m.ReserveStorageSet, rule=lambda m, s, t: m.ReserveStorage[s, t] <= (m.SocStorage[s, t] - m.MinimumSocStorage[s]) * m.MaximumEnergyStorage[s] * m.OutputEfficiencyEnergy[s])
    online = {t: sum(m.ReserveThermal[g, t] for g in elig) + sum(m.ReserveStorage[s, t] for s in m.Storage) for t in periods}
    off = {t: sum(m.MaximumPowerOutput[g, t] * (1 - m.UnitOn[g, t]) for g in quick) for t in periods}
    req_on, req_tot = dict(zip(periods, online_mw / base)), dict(zip(periods, total_mw / base))
    m.ReserveSlackOnline = pyo.Var(periods, within=pyo.NonNegativeReals)
    m.ReserveSlackTotal = pyo.Var(periods, within=pyo.NonNegativeReals)
    m.ReserveOnline = pyo.Constraint(periods, rule=lambda m, t: online[t] + m.ReserveSlackOnline[t] >= req_on[t])
    m.ReserveTotal = pyo.Constraint(periods, rule=lambda m, t: online[t] + off[t] + m.ReserveSlackOnline[t] + m.ReserveSlackTotal[t] >= req_tot[t])
    shortage = sum(m.ReserveSlackOnline[t] + m.ReserveSlackTotal[t] for t in periods)
    m.TotalCostObjective.expr = m.TotalCostObjective.expr + SHORTAGE_COST * base * pyo.value(m.TimePeriodLengthHours) * shortage


def reserve_table(m, md) -> pd.DataFrame:
    """Per hour (T rows) of the solved model: requirement and provision in MW (online thermal, storage, offline quick-start), shortage slack in MW, duals in $/MW-h (dual_online, dual_total).
    Call after solving; duals need m.dual loaded."""
    base = md.data["system"]["baseMVA"]
    periods = list(m.TimePeriods)
    th = pd.Series({k: pyo.value(v) for k, v in m.ReserveThermal.items()}).groupby(level=1).sum().reindex(periods)
    st = pd.Series({k: pyo.value(v) for k, v in m.ReserveStorage.items()}, dtype=float)
    st = (st.groupby(level=1).sum() if len(st) else st).reindex(periods).fillna(0.0)
    quick = m._reserve_quick
    off = pd.Series({t: sum(pyo.value(m.MaximumPowerOutput[g, t] * (1 - m.UnitOn[g, t])) for g in quick) for t in periods})
    return pd.DataFrame({"req_online_mw": [pyo.value(m.ReserveOnline[t].lower) * base for t in periods],
                         "req_total_mw": [pyo.value(m.ReserveTotal[t].lower) * base for t in periods],
                         "thermal_mw": th.to_numpy() * base, "storage_mw": st.to_numpy() * base, "quick_offline_mw": off.to_numpy() * base,
                         "slack_online_mw": [pyo.value(m.ReserveSlackOnline[t]) * base for t in periods],
                         "slack_total_mw": [pyo.value(m.ReserveSlackTotal[t]) * base for t in periods],
                         "dual_online": [float(m.dual.get(m.ReserveOnline[t], 0.0)) / base for t in periods],
                         "dual_total": [float(m.dual.get(m.ReserveTotal[t], 0.0)) / base for t in periods]})
