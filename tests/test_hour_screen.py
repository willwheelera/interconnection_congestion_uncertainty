import pytest
import numpy as np

from src.cases import registry
from src.model import evaluator
from src.sweeps import hour_screen

CASE = "activsg2000_v12_lev20g"


def test_snapshot_override_and_default():
    case = registry.get(CASE)
    snaps = hour_screen.load_hours(["04"], hours=["2025-04-15 00:00:00", "2025-04-15 01:00"])
    assert [s["timestamp"] for s in snaps] == ["2025-04-15 00:00:00", "2025-04-15 01:00:00"]
    over = evaluator.SnapshotParallel(case, case.relief_buses(), snapshots=snaps)
    assert over.snapshots == snaps
    default = evaluator.SnapshotParallel(case, case.relief_buses())
    assert default.snapshots == case.snapshots()


def test_config_vectors():
    case = registry.get(CASE)
    c = hour_screen.config_vectors(case, "none,all,draw:bernoulli:1")
    assert c["none"].sum() == 0 and c["all"].sum() == case.ngen
    again = hour_screen.config_vectors(case, "draw:bernoulli:1")["draw:bernoulli:1"]
    assert np.array_equal(again, c["draw:bernoulli:1"])


def test_group_config():
    case = registry.get(CASE)
    groups = case.candidate_groups()
    c = hour_screen.config_vectors(case, "group:1")["group:1"]
    assert np.flatnonzero(c).tolist() == groups[1]


def test_select_hours_disjoint_weights():
    import pandas as pd
    from src.sweeps import select_screen_hours as s
    idx = pd.date_range("2025-01-01", periods=400, freq="h")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"load": rng.random(400), "renewable": rng.random(400)}, index=idx)
    df["net"] = df.load - df.renewable
    out = s.select_hours(df, np.random.default_rng(1), n=10)
    assert out.hour.is_unique and len(out) == 40
    assert out[out.stratum == "a_load"].hour.isin(df.load.nlargest(10).index).all()
    assert out[out.stratum == "d_random"].stratum_size.iloc[0] == 370
    assert abs(out.weight.sum() - 1.0) < 1e-12


def test_select_hours_incomplete_screen_fails():
    import pandas as pd
    import pytest
    from src.sweeps.select_hours import check_complete
    hrs = pd.date_range("2025-01-01", periods=3, freq="h")
    full = pd.DataFrame({"hour": list(hrs) * 2, "config": ["a"] * 3 + ["b"] * 3})
    check_complete(full, hrs, ["a", "b"])
    with pytest.raises(SystemExit):
        check_complete(full.iloc[:-1], hrs, ["a", "b"])


def test_check_stamp(tmp_path):
    (tmp_path / "mu_cache").mkdir()
    hour_screen.check_stamp(tmp_path, 20, ["a", "b"])
    hour_screen.check_stamp(tmp_path, 20, ["a", "b"])
    (tmp_path / "mu_cache" / "part_00000000.parquet").write_text("")
    hour_screen.check_stamp(tmp_path, 20, ["a", "b", "c"])
    with pytest.raises(RuntimeError, match="clear"):
        hour_screen.check_stamp(tmp_path, 40, ["a", "b"])
    with pytest.raises(RuntimeError, match="clear"):
        hour_screen.check_stamp(tmp_path, 20, ["a", "x"])
    (tmp_path / "run_stamp.json").unlink()
    with pytest.raises(RuntimeError, match="no run_stamp"):
        hour_screen.check_stamp(tmp_path, 20, ["a"])
