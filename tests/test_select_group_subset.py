import json

import numpy as np

from src.cases.select_group_subset import choose_subset, group_loading, subset_queue
from src.paths import DATA


def test_group_loading_hand_case():
    S = np.array([[0.5, -0.5, 0.0], [0.0, 1.0, 1.0]])
    L = group_loading(S, np.array([100.0, 200.0, 300.0]), [[0, 1], [2]])
    assert np.allclose(L, [[150.0, 200.0], [0.0, 300.0]])


def test_choose_subset_sizes_and_fuels():
    sizes = np.array([5, 5, 4, 6, 5])
    fuels = ["a", "a", "b", "b", "a"]
    L = np.array([[100.0], [100.0], [100.0], [100.0], [10.0]])
    chosen = choose_subset(sizes, fuels, L, np.array([1.0]), 20)
    assert sizes[chosen].sum() == 20 and len({fuels[g] for g in chosen}) >= 2


def test_lev20g_queue_is_whole_levfull_groups():
    src = json.loads((DATA / "activsg2000_v12_levfull" / "queue.json").read_text())
    new = json.loads((DATA / "activsg2000_v12_lev20g" / "queue.json").read_text())
    groups = json.loads((DATA / "activsg2000_v12_levfull" / "laws" / "mrf_cobuild.json").read_text())["groups"]
    assert len(new["candidates"]) == 20
    by_inr = {c["inr"]: i for i, c in enumerate(src["candidates"])}
    members = [{by_inr[c["inr"]] for c in (new["candidates"][i] for i in g)} for g in new["groups"]]
    assert all(c == src["candidates"][by_inr[c["inr"]]] for c in new["candidates"])
    assert all(m in [set(g) for g in groups] for m in members)
    chosen = [k for k, g in enumerate(groups) if set(g) in members]
    again, _ = subset_queue(src, groups, chosen)
    assert again["candidates"] == new["candidates"] and again["groups"] == new["groups"]
