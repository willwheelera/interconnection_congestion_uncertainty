from types import SimpleNamespace

import numpy as np

from src.sweeps.uc_day_screen import audit_unmodeled

NAMES = ["a", "b", "c"]
ENDS = {"a": ("1", "2"), "b": ("2", "3"), "c": ("1", "3")}
BUSES = {"1": 0, "2": 1, "3": 2}


def solve_angles(inj, drop=None):
    """DC angles of the triangle (reactance 0.1 each, bus 1 reference), optionally without one branch."""
    B = np.zeros((3, 3))
    for n in NAMES:
        if n != drop:
            i, j = (BUSES[e] for e in ENDS[n])
            B[[i, j], [i, j]] += 10.0
            B[i, j] -= 10.0
            B[j, i] -= 10.0
    va = np.zeros(3)
    va[1:] = np.linalg.solve(B[1:, 1:], inj[1:])
    return va


def flows(va, drop=None):
    return np.array([0.0 if n == drop else 10.0 * (va[BUSES[ENDS[n][0]]] - va[BUSES[ENDS[n][1]]]) for n in NAMES])


class FakePTDF:
    """Tiny stand-in for EGRET's PTDF object; the post-contingency delta is brute force re-solved."""

    def __init__(self, limit):
        self.branches_keys = self.branches_keys_masked = NAMES
        self._branches = {n: {"from_bus": ENDS[n][0], "to_bus": ENDS[n][1], "resistance": 0.0, "reactance": 0.1} for n in NAMES}
        self._busname_to_index_map, self._reference_bus = BUSES, "1"
        self.contingencies = NAMES
        self.contingency_compensators = {n: SimpleNamespace(branch_out=n) for n in NAMES}
        self._branchname_to_index_map = {n: i for i, n in enumerate(NAMES)}
        self.contingency_limits_array = np.full(3, limit)
        self.branch_limits_array = np.full(3, 10.0)
        self.inj = np.array([0.0, 0.0, 0.0])

    def calculate_PFV(self, b):
        va = solve_angles(self.inj)
        return flows(va), None, va

    def calculate_PFV_delta(self, name, f, va):
        return flows(solve_angles(self.inj, name), name) - f


def model(limit, monitored):
    ptdf = FakePTDF(limit)
    ptdf.inj = np.array([1.0, 0.0, -1.0])
    b = SimpleNamespace(_PTDF=ptdf, _contingencies_monitored=monitored, _idx_monitored=[])
    return SimpleNamespace(TimePeriods=[0], TransmissionBlock={0: b})


def test_uncarried_overload_is_reported():
    r = audit_unmodeled(model(0.9, []))
    assert abs(r["worst_overload_pu"] - 0.1) < 1e-12
    assert abs(r["max_loading"] - 1.0 / 0.9) < 1e-12
    assert r["lodf_vs_egret_max_diff_pu"] < 1e-12


def test_clean_case_reports_zero():
    r = audit_unmodeled(model(2.0, []))
    assert r["worst_overload_pu"] == 0.0 and r["n_over"] == 0 and r["max_loading"] <= 0.5 + 1e-12


def test_carried_rows_are_excluded():
    r = audit_unmodeled(model(0.9, [("c", 0), ("c", 1), ("a", 2), ("b", 2)]))
    assert r["worst_overload_pu"] == 0.0 and r["worst_overload_pu_outside_set"] == 0.0
