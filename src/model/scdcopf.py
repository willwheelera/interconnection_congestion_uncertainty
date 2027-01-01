"""One configuration -> congestion duals, under the case's recipe.

This is the single place the physical model lives.  Everything above it (sweeps,
samplers, descriptors) treats a configuration as a bit vector and gets back
`{constraint_id: mu}`; everything below it is EGRET.

A *configuration* is a bit vector over the case's queue candidates, 1 if that project
is built.  Rather than rebuild the model per configuration, `build_persistent` builds it
once with every candidate present and `solve_config` applies a configuration by setting
each candidate's upper bound to its capacity or to zero and warm re-solving.  That
carries the basis, the PTDF factorization, and the accumulated lazy contingency
constraints across configurations, which is what makes a 2^20 sweep affordable.

Constraint ids are `base:{line}` for normal thermal limits and `ctg:{contingency}:{line}`
for post-contingency ones, the same in both case families.

The recipe (emergency factor, ORDC relief, shadow-price cap) comes off the case record,
so a case is solved at its own recipe with no environment variables and no per-family
branch here.  `snapshot=None` is the single-load-level path used by the IEEE queue cases;
a snapshot record scales loads by weather zone and derates renewables to that hour.
"""

import json
import logging
from pathlib import Path

import pandas as pd
import pyomo.environ as pyo
import egret.common.lazy_ptdf_utils as lpu
from egret.common.solver_interface import _solve_model
from egret.data.model_data import ModelData
from egret.data.ptdf_utils import VirtualPTDFMatrix
from egret.model_library.defn import BasePointType
from egret.models.dcopf import _lazy_ptdf_dcopf_model_solve_loop
from egret.models.scopf import create_scopf_model

from src.model.dropped_flows import DroppedFlowCheck
from src.model.enforce_contingencies import ContingencyEnforcer
from src.model.battery import add_battery_generators, mode_range
from src.model.fleet import apply_fleet_recipe
from src.model.relief import (add_lostload_generators_ordc, add_queue_generators,
                          make_renewables_curtailable, tag_base_renewables,
                          scale_loads_by_zone, scale_renewables_by_snapshot,
                          set_emergency_factor, load_wind_regions, wind_unit_cf)
from src.model.soft_limits import enable_soft_limits

# EGRET calls `quicksum(..., linear=True)` when it declares a thermal limit, and Pyomo
# deprecated that argument in 6.6.0 and ignores it -- the expression it builds is
# unchanged.  Pyomo dedupes by call site, so this is four lines per process, times a
# node's worth of workers.  Silence that one logger rather than the whole of pyomo.core.
logging.getLogger("pyomo.core.util").setLevel(logging.ERROR)

# How many violations EGRET's lazy loop may track in one pass.  Its default of 5 is wrong
# for this recipe.  The soft thermal limits leave several monitored constraints violated at
# the optimum on purpose -- that is what caps mu -- and those permanent violations fill the
# store, so the loop reaches `viol_num == mon_viol_num`, reports "terminating with monitored
# violations", and stops before it has added smaller violations on constraints not yet in
# the model.  Measured on activsg2000_original_v12, snapshot 2025-02-19 06:00, full
# contingency set: at 5 the solve misses contingency 457 and returns objective 1273673 with
# sum_mu 25288; at 200 it adds it and returns 1275136 with sum_mu 28770.  The value only has
# to exceed the number of simultaneously soft-violated constraints.
MAX_VIOLATIONS_PER_ITERATION = 200

# Output above which an ORDC relief generator counts as active, and its bus therefore
# needs relief.  `cases.texas.select_relief_set` is what this exists for.
RELIEF_ACTIVE_TOL_MW = 0.05


def extract_signed_mu(m, base_mva: float) -> dict[str, float]:
    """{constraint_id: signed dual / baseMVA} for every binding base and post-contingency limit."""
    duals = {}
    for bn, con in m.ineq_pf_branch_thermal_bounds.items():
        mu = (m.dual.get(con, 0.0) or 0.0) / base_mva
        if abs(mu) > 1e-6:
            duals[f"base:{bn}"] = mu
    for (cn, bn), con in m.ineq_pf_contingency_branch_thermal_bounds.items():
        mu = (m.dual.get(con, 0.0) or 0.0) / base_mva
        if abs(mu) > 1e-6:
            duals[f"ctg:{cn}:{bn}"] = mu
    return duals


def extract_mu(m, base_mva: float) -> dict[str, float]:
    """{constraint_id: mu} for every binding base and post-contingency thermal limit."""
    return {k: abs(v) for k, v in extract_signed_mu(m, base_mva).items()}


def energy_price(m, base_mva: float) -> float:
    """System energy price lambda ($/MWh): the dual of the system power balance."""
    return float(m.dual[m.eq_p_balance]) / base_mva


class PersistentModel:
    """A built SCDCOPF plus its persistent solver, reusable across configurations."""

    def __init__(self, m, md_scaled, solver, cap_pu, base_mva, screened):
        self.m = m
        self.md = md_scaled
        self.solver = solver
        self.cap_pu = cap_pu                 # {generator name: pu upper bound when built}
        self.names = list(cap_pu)
        self.base_mva = base_mva
        self.screened = screened             # contingency names actually in the model
        self.pinned = {}                     # generator name -> output (pu) held fixed (diagnostics)
        self.bipolar = {}                    # battery generator -> (lo, hi) fractions of capacity (lo < 0: may charge)
        self._check = None                   # DroppedFlowCheck, built on first audit
        # Every solve ends through this: EGRET's lazy loop can return with contingency
        # constraints unchecked, and no result leaves here on a dispatch it has not held.
        self.enforcer = ContingencyEnforcer(m, md_scaled)
        # {relief generator: its bus}, so active_relief scans the relief generators only
        # and not every generator in the fleet.
        self.relief_bus = {nm: g["bus"] for nm, g
                           in md_scaled.data["elements"]["generator"].items()
                           if nm.startswith("lostload_")}

    def solve(self, config) -> dict[str, float]:
        """Apply a configuration via candidate bounds, warm re-solve, enforce, return mu."""
        for on, name in zip(config, self.names):
            lo, hi = self.bipolar.get(name, (None, 1.0))
            self.m.pg[name].setub(hi * self.cap_pu[name] if on else 0.0)
            if lo is not None:
                self.m.pg[name].setlb(lo * self.cap_pu[name] if on else 0.0)
            self.solver.update_var(self.m.pg[name])
        for name, val in self.pinned.items():
            self.m.pg[name].setlb(val)
            self.m.pg[name].setub(val)
            self.solver.update_var(self.m.pg[name])
        _solve_model(self.m, self.solver, solver_tee=False, return_solver=True,
                     set_instance=False)
        _lazy_ptdf_dcopf_model_solve_loop(self.m, self.md, self.solver, solver_tee=False)
        self.enforcer.enforce(self.m, self.solver)
        self.signed_mu = extract_signed_mu(self.m, self.base_mva)
        self.lam = energy_price(self.m, self.base_mva)
        return {k: abs(v) for k, v in self.signed_mu.items()}

    def battery_mw(self, ids) -> list[float]:
        """Net output (MW, negative = charging) of each battery id at the last solve."""
        return [self.m.pg[f"queue_{i}"].value * self.base_mva for i in ids]

    def objective(self) -> float:
        """Value of the active objective at the last solve."""
        return float(pyo.value(next(self.m.component_data_objects(pyo.Objective, active=True))))

    def load_shed(self) -> float:
        """System-wide fallback shed at the current solution (MW)."""
        return float(pyo.value(self.m.p_load_shed)) * self.base_mva

    def active_relief(self, tol_mw: float = RELIEF_ACTIVE_TOL_MW) -> set:
        """Buses whose ORDC relief generator is producing at the current solution."""
        return {bus for nm, bus in self.relief_bus.items()
                if (self.m.pg[nm].value or 0.0) * self.base_mva > tol_mw}

    def audit_dropped(self, full_case) -> list[tuple]:
        """Contingencies dropped by screening that are violated at the current dispatch.

        An empty result proves the screened solution is also the full problem's solution:
        adding already-satisfied constraints cannot change the optimum.  Each entry is
        (contingency, worst branch, |post-outage flow| pu, emergency limit pu).  The check
        is built on first use, which is when the dropped set is known.  A model built
        before its case has been screened carries every contingency and so drops none,
        which is empty for the same reason.
        """
        if self._check is None:
            ptdf = build_audit_ptdf(self.md, full_case)
            dropped = {cn for cn in ptdf.contingencies if cn not in self.screened}
            self._check = DroppedFlowCheck(ptdf, dropped)
        return self._check.violations(self.m)


def build_audit_ptdf(md, full_case, extra: dict | None = None) -> VirtualPTDFMatrix:
    """Full-contingency PTDF on `md`'s topology, whatever contingencies `md` carries.

    Reuses md's branches and buses -- so passing a solve model's scaled ModelData gives
    identical ratings and ordering -- but attaches the *complete* contingency set, so
    post-outage flows can be computed for the contingencies a screened case omits.
    PTDF is pure topology, so an unscaled case read straight from JSON works too when
    only the shift factors are wanted.  `extra` = further {name: contingency} entries added to the set (the file's definition wins on a shared name).
    """
    branches = dict(md.elements(element_type="branch"))
    buses = dict(md.elements(element_type="bus"))
    ref = md.data["system"]["reference_bus"]
    full = {**(extra or {}), **json.loads(Path(full_case).read_text())["elements"]["contingency"]}
    return VirtualPTDFMatrix(branches, buses, ref, BasePointType.FLATSTART,
                             lpu.populate_default_ptdf_options(None),
                             branches_keys=tuple(branches), buses_keys=tuple(buses),
                             contingencies=full)


def build_persistent(case, snapshot=None, screened=True, threads=0,
                     *, relief_buses, batteries=None, battery_modes=None, edit_generators=None, keep_contingencies=None) -> PersistentModel:
    """Build the case's SCDCOPF once with every candidate present, ready for warm re-solves.

    `snapshot` is one record from the case's snapshot collection (zone load scales and
    per-fuel capacity factors) or None for a single-load-level case.  A built candidate's
    online bound is its capacity derated by the snapshot's capacity factor for its fuel,
    so solar and wind availability tracks the hour.

    `relief_buses` has no default: it is `case.relief_buses()` for every caller except
    `cases.texas.select_relief_set`, which exists to choose that set and so passes the set
    it is testing (or `relief.ALL_LOAD_BUSES` for the full-relief baseline).

    `batteries` is None (a Battery candidate is a free 0..capacity generator) or {candidate id:
    v $/MWh}: those batteries become bipolar resources priced by v (see model.battery).
    `battery_modes` optionally restricts each to its full-day mode {id: +1 discharge, -1 charge, 0 idle}.
    `edit_generators` is None or a function called on the generator dict right after the fleet recipe (in place).
    `keep_contingencies` is None or the contingency names kept in the model (others are dropped).
    """
    recipe = case.recipe
    cf = (snapshot or {}).get("renewable_cf") or {}
    candidates = case.candidates() if case.candidates_file else []

    md = ModelData.read(str(case.solve_file(screened)))
    if keep_contingencies is not None:
        ctg = md.data["elements"]["contingency"]
        md.data["elements"]["contingency"] = {k: ctg[k] for k in keep_contingencies}
    set_emergency_factor(md, recipe.emergency_factor)
    month = pd.Timestamp(snapshot["timestamp"]).month if recipe.ercot_thermal_costs else None
    apply_fleet_recipe(md.data["elements"]["generator"], recipe, month)
    if edit_generators:
        edit_generators(md.data["elements"]["generator"])
    if recipe.curtailable_renewables:
        tag_base_renewables(md)
    add_queue_generators(md, candidates, [1] * len(candidates))
    add_battery_generators(md, candidates, batteries or {}, battery_modes or {})
    if recipe.curtailable_renewables:
        make_renewables_curtailable(md, recipe.renewable_offer)
    scale_loads_by_zone(md, (snapshot or {}).get("zone_scales"))
    scale_renewables_by_snapshot(md, cf or None, wind_unit_cf(snapshot, load_wind_regions(case)))
    add_lostload_generators_ordc(md, recipe.ordc_min, recipe.ordc_max, recipe.ordc_blocks,
                                 buses=relief_buses)

    m, md_scaled = create_scopf_model(md, include_feasibility_slack=True)
    m._ptdf_options["max_violations_per_iteration"] = MAX_VIOLATIONS_PER_ITERATION
    base_mva = md.data["system"]["baseMVA"]
    enable_soft_limits(m, recipe.shadow_price_cap, base_mva)
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)

    solver = pyo.SolverFactory("gurobi_persistent")
    solver.options["OutputFlag"] = 0
    if threads:
        solver.options["Threads"] = threads
    solver.set_instance(m)

    cap_pu = {f"queue_{c['id']}": cf.get(c["fuel"], 1.0) * c["capacity_mw"] / base_mva
              for c in candidates}
    pm = PersistentModel(m, md_scaled, solver, cap_pu, base_mva,
                         set(md.data["elements"]["contingency"]))
    pm.bipolar = {f"queue_{i}": mode_range((battery_modes or {}).get(i)) for i in (batteries or {})}
    return pm


def scalar_target(mus: dict[str, float]) -> float:
    """The sampling target: max mu over constraints (0 when nothing binds)."""
    return max(mus.values(), default=0.0)
