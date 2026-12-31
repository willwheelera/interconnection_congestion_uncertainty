"""Operational energy storage capacity (MW) per month of 2025 from the ERCOT MORA workbooks.

Reads data/ercot_mora/MORA_<Month>2025.xlsx (sheet "Capacity by Resource Category"); takes the first row whose label starts with
"Energy Storage" (some months add ", Available State of Charge"), which is under "Operational Resources" (the second is under "Planned Resources"),
column "Installed Capacity Rating".  Writes data/ercot/mora_storage_2025.csv (month, storage_mw).

Usage:  uv run python -m src.ercot.mora_storage
"""
import calendar

import pandas as pd

from src.cases.registry import DATA

MORA_DIR = DATA / "ercot_mora"
OUT = DATA / "ercot" / "mora_storage_2025.csv"
SHEET = "Capacity by Resource Category"


def operational_storage_mw(path) -> float:
    """Operational energy storage installed capacity rating (MW) in one MORA workbook (path)."""
    x = pd.read_excel(path, sheet_name=SHEET, header=None)
    return float(x[x[1].astype(str).str.startswith("Energy Storage")].iloc[0, 2])


def mora_file(month: int):
    """Path of the 2025 workbook of month (1-12); full or three-letter month name in the file name."""
    for name in (calendar.month_name[month], calendar.month_abbr[month]):
        p = MORA_DIR / f"MORA_{name}2025.xlsx"
        if p.exists():
            return p
    raise FileNotFoundError(f"no MORA workbook for 2025-{month:02d}")


def storage_table() -> pd.DataFrame:
    """DataFrame (12 rows) with columns month, storage_mw; a month with no workbook (Feb 2025 is unpublished)
    is linearly interpolated between its neighbors."""
    mw = []
    for m in range(1, 13):
        try:
            mw.append(operational_storage_mw(mora_file(m)))
        except FileNotFoundError:
            mw.append(float("nan"))
    return pd.DataFrame({"month": range(1, 13), "storage_mw": pd.Series(mw).interpolate()})


def main() -> None:
    t = storage_table()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT, index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
