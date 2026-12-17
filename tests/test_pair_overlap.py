import numpy as np

from src.dependence.pair_overlap import haversine_km, loading_share, weighted_cosine


def test_weighted_cosine_hand_case():
    s = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    w = np.array([1.0, 3.0])
    c = weighted_cosine(s, w)
    assert np.allclose(np.diag(c), 1.0)
    assert np.isclose(c[0, 1], 1 / 2)
    assert np.isclose(c[0, 2], 0.0)


def test_loading_share_hand_case():
    s = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]])
    w = np.array([1.0, 3.0])
    sh = loading_share(s, w)
    assert np.isclose(sh[0, 1], 1.0 / 2.5)
    assert np.isclose(sh[0, 2], 0.0)


def test_haversine_one_degree():
    d = haversine_km(np.array([0.0, 1.0]), np.array([0.0, 0.0]))
    assert np.isclose(d[0, 1], 111.19, atol=0.1)
