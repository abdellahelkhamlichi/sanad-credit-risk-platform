"""IFRS 9 stage allocation.

Days past due are not published by the SBA, so the usual 30/90-day triggers cannot be observed. Two proxies:

* stage 2: the PD has risen since origination, or the loan has passed its recorded maturity without being repaid;
* stage 3: the loan has passed its recorded maturity *and* that maturity is not a whole number of years, the mark
  left on loans in trouble (docs/leakage_study.md). Of the past loans in that position, 59% were charged off,
  against 8% of matured loans with a regular term.
"""

from __future__ import annotations

import duckdb
import numpy as np

from sanad.config import cfg


def allocate(pd_now, pd_origination, months_past_maturity=None, irregular_term=None, rules: dict | None = None):
    r = rules or cfg()["ifrs9"]
    s = r["sicr"]
    now, orig = np.asarray(pd_now, float), np.asarray(pd_origination, float)
    significant = (now >= s["relative_increase"] * orig) & (now - orig >= s["absolute_increase"])
    stage = np.where(significant | (now >= s["pd_backstop"]), 2, 1)
    if months_past_maturity is not None:
        matured = np.asarray(months_past_maturity) > r["stage3_months_past_maturity"]
        stage = np.where(matured, np.where(np.asarray(irregular_term, bool), 3, 2), stage)
    return stage


def stage3_pd(con: duckdb.DuckDBPyConnection) -> float:
    """Share of loans in the stage 3 situation that ended in a charge-off rather than a repayment."""
    return con.execute(
        "SELECT avg(CASE WHEN cause = 1 THEN 1.0 ELSE 0.0 END) FROM loans WHERE cause IN (1, 2)"
        " AND term_recorded % 12 <> 0 AND date_diff('day', approval_date, exit_date) / 30.44 - term_recorded > $m",
        {"m": cfg()["ifrs9"]["stage3_months_past_maturity"]}).fetchall()[0][0]
