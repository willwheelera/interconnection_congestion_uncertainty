import pandas as pd

from src.ercot.spike_constraints import aggregate, hour_rows, summarize


def toy():
    ts = ["2025-01-15T05:00:00", "2025-01-15T05:05:00", "2025-01-15T06:00:00"]
    rows = []
    for t, a, b in zip(ts, [10.0, 0.0, 99.0], [0.0, 0.0, 5.0]):
        rows.append(dict(SCEDTimestamp=t, ConstraintName="WESTEX", ContingencyName="BASE CASE", ShadowPrice=a,
                         FromStation=None, ToStation=None, FromStationkV=0.0, ToStationkV=0.0))
        rows.append(dict(SCEDTimestamp=t, ConstraintName="L1", ContingencyName="C9", ShadowPrice=b,
                         FromStation="A", ToStation="B", FromStationkV=138.0, ToStationkV=138.0))
    return pd.DataFrame(rows)


def test_filter_and_aggregate():
    hours = pd.DataFrame({"date": ["2025-01-15"], "hour": [5], "lam": [100.0]})
    rows = hour_rows(toy(), hours)
    assert len(rows) == 4
    agg = aggregate(rows)
    assert list(agg["ConstraintName"]) == ["WESTEX"]
    r = agg.iloc[0]
    assert r["n_binding"] == 1 and r["is_interface"]
    assert r["mean_price_hour"] == 5.0 and r["mean_price_binding"] == 10.0
    s = summarize(agg, hours)
    assert s.iloc[0]["n_binding"] == 1 and s.iloc[0]["top1"].startswith("WESTEX[IF]")
