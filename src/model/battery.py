"""Battery as one resource in the hourly solve.

A built battery has output p in [-P, +P] (negative = charging) with a convex piecewise-linear cost with its
breakpoint at 0: slope v/eta_d + DEG_COST for p > 0 (discharge offer) and v*eta_c for p < 0 (charge bid), where v ($/MWh) is the
value of stored energy in that hour (the dual of the day's state-of-charge balance).  An optional mode restricts p to
[0, P] (discharge hour), [-P, 0] (charge hour) or 0, at the linear cost of that side.  Parameters are fixed by
decision: energy = DURATION_H x power, round-trip efficiency ROUND_TRIP split evenly, start and end of the day at
SOC_START.
"""

import math

from egret.data.model_data import ModelData

from src.model.relief import linear_cost

DURATION_H = 2.0
ROUND_TRIP = 0.85
ETA = math.sqrt(ROUND_TRIP)      # eta_c = eta_d
SOC_START = 0.5
V_NEG_TOL = 1e-3                 # $/MWh, v below -V_NEG_TOL counts as negative
DEG_COST = 15.0                  # $/MWh discharged (grid side); rounded CAISO 2026 proposed default storage VOM (14.74), papers/CAISO2026_VOM_cost_review_final_proposal.pdf p.11


def is_battery(candidate: dict) -> bool:
    """True for a queue candidate whose fuel is Battery."""
    return candidate.get("fuel") == "Battery"


def battery_cost_curve(cap_mw: float, v: float) -> dict:
    """Piecewise cost over [-cap, cap] ($ cumulative) with slopes v*ETA (charge), v/ETA + DEG_COST (discharge).

    Errors if the curve is not convex (discharge slope below charge slope)."""
    if v / ETA + DEG_COST < v * ETA - 1e-9:
        raise ValueError(f"battery cost curve not convex at v = {v:.3f} $/MWh")
    return {"data_type": "cost_curve", "cost_curve_type": "piecewise",
            "values": [(-cap_mw, -cap_mw * v * ETA), (0.0, 0.0), (cap_mw, cap_mw * (v / ETA + DEG_COST))]}


def mode_range(mode) -> tuple[float, float]:
    """(lo, hi) output as fractions of capacity: None free, +1 discharge, -1 charge, 0 idle."""
    return {None: (-1.0, 1.0), 1: (0.0, 1.0), -1: (-1.0, 0.0), 0: (0.0, 0.0)}[mode]


def add_battery_generators(md: ModelData, candidates: list[dict], v: dict, modes: dict) -> None:
    """Make each battery id in v ({id: $/MWh}) a bipolar generator; modes ({id: +1/-1/0}) restricts it.

    Unrestricted: p in [-P, P], convex curve.  Mode +1: p in [0, P] at v/ETA; -1: p in
    [-P, 0] at v*ETA per MW of injection; 0: p = 0.  Call after add_queue_generators."""
    gens = md.data["elements"]["generator"]
    for c in candidates:
        if is_battery(c) and c["id"] in v:
            cap, vv, mode = float(c["capacity_mw"]), float(v[c["id"]]), modes.get(c["id"])
            lo, hi = mode_range(mode)
            slope = {1: vv / ETA + DEG_COST, -1: vv * ETA, 0: 0.0}.get(mode)
            cost = battery_cost_curve(cap, vv) if mode is None else linear_cost(slope)
            gens[f"queue_{c['id']}"].update(p_min=lo * cap, p_max=hi * cap, p_cost=cost)
