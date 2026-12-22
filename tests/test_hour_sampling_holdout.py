import numpy as np

from src.sweeps.hour_sampling_holdout import hour_scores, missed_constraints, mixed_probs


def test_mixed_probs_sum_and_floor():
    rng = np.random.default_rng(0)
    score = rng.random(1000) ** 4
    pi = mixed_probs(score, 100, 0.25)
    assert abs(pi.sum() - 100) < 1e-6
    assert pi.min() >= 0.25 * 100 / 1000 - 1e-12 and pi.max() <= 1.0


def test_missed_constraint_detected():
    mu = np.zeros((50, 3, 2), np.float32)
    mu[:, 2, 1] = 500.0
    mu[:, :, 0] = 1000.0
    assert missed_constraints(mu, [0, 1], [2]).tolist() == [False, True]
    score, _ = hour_scores(mu[:, :2, :])
    assert score.shape == (50,)
