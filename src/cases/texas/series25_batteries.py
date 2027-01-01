"""In-service battery units (AUX fuel code MWH) of Texas2k_series25, as generator keys of data/texas2k_series25.json."""
import json
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.cases.registry import DATA
from src.cases.texas.compare_series25 import NEW_M

AUX = NEW_M.with_suffix(".AUX")


def aux_gen_rows() -> list[str]:
    """Data lines of the AUX `Gen` block (one per generator, in the .m generator order)."""
    lines = AUX.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("Gen (BusNum,ID,Status"))
    block = lines[start:]
    first = next(i for i, l in enumerate(block) if l.strip() == "{") + 1
    return block[first:next(i for i, l in enumerate(block) if l.strip() == "}")]


def battery_keys(gens: dict, include_open: bool = True) -> list[str]:
    """Generator keys (list of str) whose AUX row has fuel MWH and is Closed (or Open too if include_open); bus and p_max are checked against the JSON."""
    rows = aux_gen_rows()
    assert len(rows) == len(gens)
    keys = []
    for (key, g), row in zip(gens.items(), rows):
        f = re.findall(r'"[^"]*"|\S+', row)
        assert int(f[0]) == int(g["bus"])
        if (f[2] == '"Closed"' or include_open) and '"MWH"' in f:
            assert abs(float(f[10]) - g["p_max"]) < 1e-3
            keys.append(key)
    return keys


@lru_cache(maxsize=None)
def case_generators(path: Path) -> dict:
    """Generator dict of the case JSON at path (cached; do not mutate)."""
    return json.loads(path.read_text())["elements"]["generator"]


def mora_scale_factor(case, month: int) -> float:
    """MORA operational storage MW of `month` (data/ercot/mora_storage_2025.csv) over the total pmax (MW) of the case's MWH units."""
    mora = pd.read_csv(DATA / "ercot" / "mora_storage_2025.csv").set_index("month").storage_mw
    gens = case_generators(case.paths["case"])
    return float(mora[month] / sum(gens[k]["p_max"] for k in battery_keys(gens)))


def scale_batteries(gens: dict, factor: float) -> list[str]:
    """In place: every MWH unit in service with p_max times factor; returns their keys."""
    keys = battery_keys(gens)
    for k in keys:
        gens[k]["in_service"] = True
        gens[k]["p_max"] = gens[k]["p_max"] * factor
    return keys
