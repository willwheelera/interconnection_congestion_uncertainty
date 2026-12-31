"""In-service battery units (AUX fuel code MWH) of Texas2k_series25, as generator keys of data/texas2k_series25.json."""
import re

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
