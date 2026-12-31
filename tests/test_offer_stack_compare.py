import numpy as np

from src.sweeps.offer_stack_compare import mw_below_price, segment_table


def test_mw_below_price_two_units():
    mw = np.array([[50.0, 100.0, np.nan], [20.0, 60.0, 80.0]])
    pr = np.array([[10.0, 200.0, np.nan], [5.0, 50.0, 3000.0]])
    cap = np.array([100.0, 70.0])
    got = mw_below_price(mw, pr, cap, np.array([10.0, 100.0, 5000.0]))
    assert np.allclose(got, [[50, 50, 100], [20, 60, 70]])


def test_segment_table_min_output_free_and_slopes():
    x = np.array([[10.0, 25.0, 50.0]])
    cost = np.array([[100.0, 100.0 + 15 * 4.0, 100.0 + 15 * 4.0 + 25 * 8.0]])
    mw, pr = segment_table(np.array([10.0]), np.array([50.0]), x, cost)
    assert np.allclose(mw, [[10, 25, 50]])
    assert pr[0, 0] == -np.inf and np.allclose(pr[0, 1:], [4.0, 8.0])
    assert np.allclose(mw_below_price(mw, pr, np.array([50.0]), np.array([1.0, 5.0, 9.0])), [[10, 25, 50]])
