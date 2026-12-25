"""Replay history one month at a time, as if the platform had been live.

Each step scores the book at a month end with a model frozen earlier, checks drift, then compares the charge-offs
of the following month with what the model expected.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sanad.features import snapshot
from sanad.models.pd_model import PDModel
from sanad.monitoring import drift


def seasonality(con, until) -> np.ndarray:
    """Charge-offs are booked unevenly over the year: average share of each calendar month, times 12."""
    s = con.execute("SELECT month(exit_date) m, year(exit_date) y, count(*) n FROM loans WHERE cause=1"
                    " AND exit_date <= $u AND year(exit_date) BETWEEN 2013 AND year($u) - 1 GROUP BY ALL",
                    {"u": pd.Timestamp(until).date()}).df()
    s["share"] = s.n / s.groupby("y").n.transform("sum") * 12
    return s.groupby("m").share.mean().reindex(range(1, 13)).to_numpy()


def step(con, model: PDModel, reference: pd.DataFrame, ref_score: np.ndarray, t, season: np.ndarray,
         ranges: dict) -> dict:
    t = pd.Timestamp(t)
    nxt = t + pd.offsets.MonthEnd(1)
    book = snapshot(con, t)
    p = model.predict(book)
    expected = float((1 - (1 - p) ** (1 / 12)).sum() * season[nxt.month - 1])
    actual = con.execute("SELECT count(*) FROM loans WHERE cause=1 AND approval_date <= $t AND exit_date > $t"
                         " AND exit_date <= $n", {"t": t.date(), "n": nxt.date()}).fetchone()[0]
    d = drift.feature_drift(reference, book)
    worst = max(d, key=d.get)
    s = drift.psi(ref_score, p)
    out = drift.out_of_range(ranges, book)
    month = drift.actual_vs_expected(int(actual), expected)
    return dict(scored_on=str(t.date()), month=str(nxt.date())[:7], loans=len(book), mean_pd=float(p.mean()),
                expected=expected, actual=int(actual), score_psi=s, score_status=drift.level(s),
                worst_feature=worst, worst_psi=d[worst], feature_psi=d,
                out_of_range=out, month_ae=month,
                # a month with almost no charge-offs is a reporting gap, not good news
                data_gap=bool(actual < 0.1 * expected))


def cumulative(rows: list[dict]) -> list[dict]:
    a = e = 0.0
    for r in rows:
        a, e = a + r["actual"], e + r["expected"]
        r["cumulative"] = drift.actual_vs_expected(int(a), e)
    return rows
