import json

import pytest
from types import SimpleNamespace

from src.cases.merge_screened import merge, union_records


def rec(date, rows):
    names = sorted({r[1].split(":")[1] for r in rows if r[1].startswith("ctg:")})
    return {"date": date, "contingencies": names, "rows": rows}


def test_union_records_counts_binding_days_and_max_dual():
    a = rec("d1", [[0, "ctg:x:l1", "mip", -5.0], [1, "ctg:y:l2", "lp", None], [1, "base:l3", "lp", 2.0]])
    b = rec("d2", [[3, "ctg:x:l9", "mip", 7.0], [4, "ctg:z:l1", "lp", None]])
    u = union_records([a, b])
    assert u == {"x": {"n_configs_bound": 2, "max_mu": 7.0}, "y": {"n_configs_bound": 0, "max_mu": 0.0},
                 "z": {"n_configs_bound": 0, "max_mu": 0.0}}


def test_merge_writes_filtered_case_and_backs_up(tmp_path):
    case_file = tmp_path / "case.json"
    case_file.write_text(json.dumps({"elements": {"contingency": {}}, "system": {}}))
    case = SimpleNamespace(name="toy", case_file=case_file, screened_file=tmp_path / "toy" / "screened.json",
                           contingency_file=tmp_path / "toy" / "contingencies.json",
                           recipe=SimpleNamespace(emergency_factor=1.2, shadow_price_cap=3500.0))
    files = []
    for i, r in enumerate([rec("d1", [[0, "ctg:x:l1", "mip", -5.0]]), rec("d2", [[0, "ctg:y:l1", "lp", None]])]):
        f = tmp_path / f"d{i}_screened.json"
        f.write_text(json.dumps(r))
        files.append(f)
    assert merge(case, files) == 2
    assert set(json.loads(case.screened_file.read_text())["elements"]["contingency"]) == {"x", "y"}
    assert merge(case, files[:1]) == 1
    assert len(list(case.screened_file.parent.glob("screened.json.bak-*"))) == 1
    assert json.loads(case.contingency_file.read_text())["n_kept"] == 1


def test_missing_file_or_empty_set_errors_before_backup(tmp_path):
    case_file = tmp_path / "case.json"
    case_file.write_text(json.dumps({"elements": {"contingency": {}}}))
    out = tmp_path / "toy"
    out.mkdir()
    (out / "screened.json").write_text("{}")
    case = SimpleNamespace(name="toy", case_file=case_file, screened_file=out / "screened.json",
                           contingency_file=out / "contingencies.json",
                           recipe=SimpleNamespace(emergency_factor=1.2, shadow_price_cap=3500.0))
    empty = tmp_path / "e_screened.json"
    empty.write_text(json.dumps(rec("d", [])))
    with pytest.raises(FileNotFoundError):
        merge(case, [empty, tmp_path / "nope.json"])
    with pytest.raises(ValueError):
        merge(case, [empty])
    assert (out / "screened.json").exists() and not list(out.glob("*.bak-*"))
