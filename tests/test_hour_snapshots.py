import pandas as pd

from src.cases.texas.build_hour_snapshots import hours_table, build_hour_collection


def test_hours_table_maps_hour_beginning_to_hour_ending():
    t = hours_table(["2025-05-16 19:00:00", "2025-01-01T23:00"])
    assert list(t["hour_ending"]) == ["20:00", "24:00"]
    assert list(t["date"]) == ["2025-05-16", "2025-01-01"]
    assert t["timestamp"][0] == "2025-05-16 19:00:00"


def test_collection_reproduces_existing_peak_snapshots():
    import json
    from src.paths import REPO_ROOT
    loads = pd.read_csv(REPO_ROOT / "data/activsg2000_load_snapshots.csv")
    ren = pd.read_csv(REPO_ROOT / "data/activsg2000_renewable_snapshots.csv")
    new = build_hour_collection(loads, ren)
    old = json.loads((REPO_ROOT / "data/activsg2000_load_collection.json").read_text())
    assert new["snapshots"] == old["snapshots"]


def test_common_hours_drops_hour_missing_from_either_dataset():
    from src.cases.texas.build_hour_snapshots import common_hours
    hrs = hours_table(["2025-03-09T01:00", "2025-03-09T02:00", "2025-12-04T05:00"])
    loads = hrs.iloc[[0, 1]].copy()
    ren = hrs.iloc[[0, 2]].copy()
    lo, re_, skipped = common_hours(hrs, loads, ren)
    assert list(lo["timestamp"]) == list(re_["timestamp"]) == ["2025-03-09 01:00:00"]
    assert skipped == ["2025-03-09 02:00:00", "2025-12-04 05:00:00"]
