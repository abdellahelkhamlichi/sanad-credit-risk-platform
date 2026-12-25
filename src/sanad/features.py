"""Point-in-time feature store.

`snapshot(con, t)` rebuilds the loan book as it stood on date t. Every feature is computed from facts dated
on or before t. `tests/unit/test_no_leakage.py` enforces this by corrupting the future and checking that
nothing changes.
"""

from __future__ import annotations

from datetime import date

import duckdb
import numpy as np
import pandas as pd

from sanad.config import cfg
from sanad.data import macro
from sanad.data.warehouse import sql

SEGMENTS = {"smr_sector": "sector", "smr_state": "state", "smr_program": "program", "smr_naics4": "naics4",
            "smr_vintage": "year(approval_date)"}
NUMERIC = ["age_months", "log_amount", "guarantee_pct", "log_jobs", "franchise", "prime_change",
           "smr_sector", "smr_state", "smr_program", "smr_naics4", "smr_vintage"]
CATEGORICAL = ["business_age", "program", "sector"]
FEATURES = NUMERIC + CATEGORICAL
# Present in the source but unusable. Kept here so the reason is written next to the code.
FORBIDDEN = {
    "term_recorded": "almost certainly updated after default: 33% charge-off when not a whole number of years, 1% otherwise",
    "BankName": "bank currently holding the loan, not the bank that granted it",
    "SoldSecMrktInd": "sale date unknown, so the flag may postdate the observation",
    "loss_amount": "outcome", "exit_date": "outcome", "cause": "outcome",
}


def as_date(t) -> date:
    return pd.Timestamp(t).date()


def segment_rates(con: duckdb.DuckDBPyConnection, t, seg: str) -> pd.Series:
    f = cfg()["features"]
    months = f["smr_naics_window_months"] if seg == "naics4" else f["smr_window_months"]
    t0 = (pd.Timestamp(t) - pd.DateOffset(months=months)).date()
    df = con.execute(sql("02_segment_rates.sql").format(seg=seg),
                     {"t": as_date(t), "t0": t0, "k": f["smr_prior_events"]}).df()
    return df.set_index("seg")["smr"]


def add_static(df: pd.DataFrame, t) -> pd.DataFrame:
    df["log_amount"] = np.log(df["amount"])
    df["log_jobs"] = np.log1p(df["jobs"].clip(0, 500))
    now = macro.monthly()["prime"].loc[: pd.Timestamp(t)].iloc[-1]
    df["prime_change"] = now - macro.prime_at(df["approval_date"])
    return df


def snapshot(con: duckdb.DuckDBPyConnection, t) -> pd.DataFrame:
    df = con.execute(sql("03_snapshot.sql"), {"t": as_date(t)}).df()
    df = add_static(df, t)
    for col, seg in SEGMENTS.items():
        key = df[seg] if seg in df else df["approval_date"].dt.year
        df[col] = key.map(segment_rates(con, t, seg)).astype(float).fillna(1.0)
    df["as_of"] = pd.Timestamp(t)
    return df


def build_segment_history(con: duckdb.DuckDBPyConnection, first="2009-10-31", last=None) -> None:
    """Month-by-month segment rates, so that a loan can be re-scored with what was known when it was granted."""
    last = last or cfg()["data_as_of"]
    rows = []
    for t in pd.date_range(first, last, freq="ME"):
        for col, seg in SEGMENTS.items():
            if col != "smr_vintage":
                s = segment_rates(con, t, seg)
                rows.append(pd.DataFrame({"month_end": t, "feature": col, "seg": s.index, "smr": s.to_numpy()}))
    history = pd.concat(rows, ignore_index=True)
    con.register("_h", history)
    con.execute("CREATE OR REPLACE TABLE segment_history AS SELECT * FROM _h")
    con.unregister("_h")


def origination_view(con: duckdb.DuckDBPyConnection, snap: pd.DataFrame) -> pd.DataFrame:
    """The same loans at the same age, but with only the information available on the day they were granted.
    Comparing both predictions isolates what has changed since origination (the IFRS 9 stage 2 question)."""
    df = snap.copy()
    known = (pd.to_datetime(df["approval_date"]) - pd.offsets.MonthEnd(1)).astype("datetime64[ns]")
    h = con.execute("SELECT * FROM segment_history").df()
    h["month_end"] = h["month_end"].astype("datetime64[ns]")
    for col, seg in SEGMENTS.items():
        if col == "smr_vintage":
            df[col] = 1.0
            continue
        s = h[h.feature == col].set_index(["month_end", "seg"])["smr"]
        df[col] = s.reindex(pd.MultiIndex.from_arrays([known, df[seg]])).fillna(1.0).to_numpy()
    df["prime_change"] = 0.0
    return df
