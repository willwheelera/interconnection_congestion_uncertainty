import numpy as np

from src.ercot.spike_hour_limits import headroom


def test_headroom_two_units():
    offered = np.array([100.0, 50.0])
    base = np.array([60.0, 70.0])
    assert np.allclose(headroom(offered, base, np.array([150.0, 150.0])), [40.0, 0.0])
    assert np.allclose(headroom(offered, base, np.array([80.0, 150.0])), [20.0, 0.0])
    assert np.allclose(headroom(offered, base, np.array([100.0, 40.0])), [40.0, 0.0])
