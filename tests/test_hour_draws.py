import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.sweeps.hour_draws import hour_groups, write_part
from src.sweeps.select_draw_hours import (bad_mask, hour_scores, pick_day_runs, pick_hours,
                                           seed_contingencies)


def test_hour_groups():
    assert [len(g) for g in hour_groups(list(range(23)), 10)] == [10, 10, 3]


def test_bad_mask():
    ts = ["2025-04-17 00:00:00", "2025-04-17 07:00:00", "2025-12-18 03:00:00", "2025-12-18 07:00:00"]
    assert list(bad_mask(ts)) == [True, False, True, False]


def test_scores_and_picks():
    hours = pd.date_range("2025-01-01", periods=24 * 60, freq="h").strftime("%Y-%m-%d %H:%M:%S")
    rng = np.random.default_rng(0)
    mu = pd.DataFrame({"hour": hours, "config": "none", "constraint": "c",
                       "mu": rng.normal(0, 10, len(hours)).astype("float32")})
    s = hour_scores(mu)
    assert len(s) == len(hours) and np.allclose(s.to_numpy(), mu["mu"].abs().to_numpy())
    top, rand = pick_hours(s, n_top=4, n_random=5, per_month=3)
    assert len(top) == 4 and len(rand) == 5 and not set(top) & set(rand)
    assert len({h[:10] for h in top}) == 4
    assert pick_hours(s, n_top=4, n_random=5, per_month=3)[1] == rand


def test_pick_day_runs():
    hours = pd.date_range("2025-01-01", periods=24 * 90, freq="h")
    score = pd.Series(1.0, index=hours.strftime("%Y-%m-%d %H:%M:%S"))
    score[score.index.str.startswith("2025-01-10")] = 5.0
    score[score.index.str.startswith("2025-01-11")] = 4.0
    score[score.index.str.startswith("2025-02-03")] = 3.0
    score[score.index.str.startswith("2025-03-05")] = 9.0
    score = score.drop("2025-03-05 04:00:00")
    out, days = pick_day_runs(score, n_days=3)
    assert days[:2] == ["2025-01-10", "2025-02-03"] and days[2].startswith("2025-03")
    assert "2025-03-05" not in days and len(out) == 24 * len(days)


def test_seed_contingencies(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"contingencies": {"a": {}, "b": {}}}))
    case = SimpleNamespace(contingency_file=f)
    assert seed_contingencies(case, {"b": 0, "c": 40, "d": 80}, {40}) == ["a", "b", "d"]


def test_write_part(tmp_path):
    for d in ("mu_cache", "solve_cache"):
        (tmp_path / d).mkdir()
    write_part(tmp_path, "part_00000000.parquet", [("h", 3, "ctg:1:2", -5.0)], [("h", 3, 7.4, 0.0)])
    mu = pd.read_parquet(tmp_path / "mu_cache" / "part_00000000.parquet")
    assert mu["draw"].dtype == np.int32 and mu["mu"].iloc[0] == -5.0
