"""LMP reconstruction from lambda and signed constraint duals, worked by hand."""

import numpy as np

from src.model.lmp_reconstruct import constraint_rows, reconstruct_lmp


class FakePTDF:
    """Three buses, bus 0 the reference; rows over buses 1 and 2."""

    def _get_ptdf_row(self, line):
        return np.array({"a": [1.0, 0.0], "b": [0.5, -0.5]}[line])

    def _get_contingency_row(self, ctg, line):
        return np.array([0.0, 2.0]) if (ctg, line) == ("c1", "a") else np.zeros(2)


def test_rows_follow_constraint_ids():
    rows = constraint_rows(FakePTDF(), ["base:b", "ctg:c1:a"])
    assert np.allclose(rows, [[0.5, -0.5], [0.0, 2.0]])


def test_lmp_by_hand():
    rows = constraint_rows(FakePTDF(), ["base:b", "ctg:c1:a"])
    lmp = reconstruct_lmp(30.0, [4.0, -1.0], rows, 0)
    assert np.allclose(lmp, [30.0, 30.0 - 2.0, 30.0 + 2.0 + 2.0])


def test_reference_bus_in_the_middle_and_no_binding():
    lmp = reconstruct_lmp(20.0, [], np.zeros((0, 2)), 1)
    assert np.allclose(lmp, [20.0, 20.0, 20.0])
