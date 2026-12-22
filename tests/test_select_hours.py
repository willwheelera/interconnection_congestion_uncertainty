import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.sweeps.hour_draws import hours_from_file, record_run, seed_names, timing_rows
from src.sweeps.select_hours import choose


def test_choose_seeded_and_weights():
    hours = pd.date_range("2025-01-01", periods=2000, freq="h").strftime("%Y-%m-%d %H:%M:%S").to_numpy()
    score = np.random.default_rng(1).random(2000) ** 4
    a = choose(hours, score, 200, 0.1, 5)
    b = choose(hours, score, 200, 0.1, 5)
    assert a.equals(b) and abs(len(a) - 200) < 60
    assert np.allclose(a["weight"], 1 / a["pi"]) and (a["pi"] >= 0.1 * 200 / 2000 - 1e-12).all()
    tot = np.mean([choose(hours, score, 200, 0.1, s)["weight"].sum() for s in range(40)])
    assert abs(tot - 2000) < 100


def test_hours_from_file_csv_and_json(tmp_path):
    pd.DataFrame({"hour": ["a", "b"], "pi": [0.5, 0.5]}).to_csv(tmp_path / "h.csv", index=False)
    (tmp_path / "h.json").write_text(json.dumps({"hours": ["c"]}))
    assert hours_from_file(tmp_path / "h.csv") == ["a", "b"]
    assert hours_from_file(tmp_path / "h.json") == ["c"]


def test_seed_names_fallback(tmp_path):
    rec = tmp_path / "contingencies.json"
    rec.write_text(json.dumps({"contingencies": {"a": {}, "b": {}}}))
    case = SimpleNamespace(data_dir=tmp_path, contingency_file=rec)
    assert seed_names(case) == ["a", "b"]
    (tmp_path / "draw_contingencies.json").write_text(json.dumps({"names": ["z"]}))
    assert seed_names(case) == ["z"]


def test_timing_rows_and_summary(tmp_path):
    r = lambda h: SimpleNamespace(snapshot=h, timing=(1.0, 0.5, 0.1))
    rows = timing_rows([7, 8], None, [[r("h1"), r("h2")], [r("h1"), r("h2")]])
    assert rows[0] == ("h1", 7, 1.0, 0.5, 0.1) and len(rows) == 4
    record_run(tmp_path, 100.0, 160.0, 4, 10, [])
    record_run(tmp_path, 200.0, 230.0, 4, 5, ["x"])
    s = json.loads((tmp_path / "run_summary.json").read_text())
    assert s["total_wall_s"] == 90.0 and s["total_solves"] == 15 and s["total_core_s"] == 360.0
