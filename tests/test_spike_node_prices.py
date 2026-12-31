import numpy as np

from src.ercot.spike_node_prices import lmp_below_offer, offer_at, resource_nodes


def test_lmp_below_offer():
    lmp = np.array([20.0, 30.0, 30.005, 45.0])
    offer = np.array([25.0, 30.0, 30.0, 40.0])
    assert lmp_below_offer(lmp, offer).tolist() == [True, False, False, False]


def test_offer_at():
    mw = np.array([[50.0, 100.0, np.nan]])
    pr = np.array([[10.0, 30.0, np.nan]])
    assert offer_at(mw, pr, np.array([50.0]), True)[0] == 30.0
    assert offer_at(mw, pr, np.array([50.0]), False)[0] == 10.0
    assert np.isnan(offer_at(mw, pr, np.array([100.0]), True)[0])


def test_resource_nodes():
    u2n = {"SUB_CC1": ["SUB_CC1_RN"], "SUB_G1": ["SUB_G1"]}
    s2n = {"PLANT": ["PLANT_A", "PLANT_B"]}
    assert resource_nodes("SUB_CC1_2", u2n, s2n) == (["SUB_CC1_RN"], "stem")
    assert resource_nodes("SUB_G1", u2n, s2n) == (["SUB_G1"], "exact")
    assert resource_nodes("PLANT_CC1_2", u2n, s2n) == (["PLANT_A", "PLANT_B"], "substation")
    assert resource_nodes("Z_Q", u2n, s2n) == ([], "none")
