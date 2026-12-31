import numpy as np

from src.cases.texas.series25_thermal_costs import STATS, ercot_stats
from src.sweeps.uc_day_run import scale_coal
import pandas as pd


def test_scale_coal_scales_only_coal():
    coal = {"src_fuel": "coal", "p_max": 400.0, "p_min": 200.0, "ramp_up_60min": 400.0, "ramp_down_60min": 400.0,
            "startup_capacity": 400.0, "shutdown_capacity": 400.0, "initial_p_output": 200.0,
            "p_cost": {"cost_curve_type": "piecewise", "values": [(200.0, 1000.0), (400.0, 5000.0)]},
            "startup_cost": [[8, 4000.0]]}
    gas = {"src_fuel": "ng", "p_max": 100.0}
    gens = {"c": coal, "g": gas}
    scale_coal(gens, 0.5)
    assert gens["c"]["p_max"] == 200.0 and gens["c"]["p_min"] == 100.0 and gens["g"]["p_max"] == 100.0
    assert gens["c"]["p_cost"]["values"] == [(100.0, 500.0), (200.0, 2500.0)]
    assert gens["c"]["startup_cost"] == [[8, 2000.0]]


def test_one_disclosure_day_per_month():
    days = pd.to_datetime(pd.read_parquet(STATS)["day"]).drop_duplicates()
    assert days.dt.month.is_unique


def test_contingency_set_all_skips_bridge_and_counts_active(tmp_path):
    from src.sweeps.uc_day_run import active_ctg_per_hour, contingency_set

    def br(a, b):
        return {"from_bus": a, "to_bus": b}

    class MD:
        data = {"elements": {"branch": {"l1": br(1, 2), "l2": br(2, 3), "l3": br(1, 3), "l4": br(3, 4)}}}

    c = contingency_set(MD, "all")
    assert set(c) == {"l1", "l2", "l3"} and c["l1"] == {"branch_contingency": "l1"}
    assert contingency_set(MD, "none") == {}
    f = tmp_path / "c.json"
    f.write_text('["l2"]')
    assert contingency_set(MD, str(f)) == {"l2": {"branch_contingency": "l2"}}
    rows = [(0, "ctg:l1:l2", 5.0), (0, "base:l1", 2.0), (2, "ctg:l3:l1", -1.0), (2, "ctg:l1:l1", 1.0)]
    assert active_ctg_per_hour(rows, 3) == [1, 0, 2]
