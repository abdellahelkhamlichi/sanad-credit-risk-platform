"""US macro series: unemployment (BLS) and bank prime rate (Federal Reserve H.15), monthly."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from sanad.config import path


@lru_cache
def monthly() -> pd.DataFrame:
    df = pd.read_csv(path("reference", "macro_monthly.csv"), parse_dates=["month_end"]).set_index("month_end")
    return df


def quarterly() -> pd.DataFrame:
    q = monthly()[["unrate", "prime"]].resample("QE").mean()
    q.index = q.index.to_period("Q")
    return q


def prime_at(dates: pd.Series) -> pd.Series:
    """Prime rate at the last month end on or before each date (nothing from the future)."""
    s = monthly()["prime"]
    pos = s.index.searchsorted(pd.DatetimeIndex(pd.to_datetime(dates)), side="right") - 1
    return pd.Series(s.to_numpy()[pos.clip(min=0)], index=dates.index)
