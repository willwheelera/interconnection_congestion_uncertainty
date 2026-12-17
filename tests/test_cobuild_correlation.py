import numpy as np

from src.sampling.cobuild_correlation import block_pair_corr, group_corr_stats, solve_coupling


def test_pair_corr_two_nodes_by_hand():
    h, cp = np.array([0.0, 0.0]), np.log(3.0)
    w = np.array([1.0, 1.0, 1.0, 3.0]) / 6.0
    m = w[1] + w[3]
    expected = (w[3] - m * m) / (m * (1 - m))
    assert np.isclose(block_pair_corr(h, cp)[0], expected)


def test_solved_coupling_reproduces_target():
    p = np.array([0.3, 0.1, 0.5, 0.2, 0.05, 0.4, 0.25, 0.15])
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
    c = solve_coupling(p, groups, 8, 4, 0.10, tol=1e-7)
    assert abs(group_corr_stats(p, groups, 8, c, 4)[0] - 0.10) < 1e-5
