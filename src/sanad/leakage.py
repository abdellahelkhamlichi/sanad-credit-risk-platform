"""Leakage study: what happens to the metrics if the recorded term is used as a predictor.

All the evidence says that `TermInMonths` is updated when a loan goes bad (the SBA data dictionary does not mention it).
The study measures how much a model gains from that field, and why the gain is an illusion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from sanad.features import FEATURES
from sanad.models import metrics as M
from sanad.models.gbm import GBM
from sanad.models.pd_model import training_set, years_back


def evidence(con) -> dict:
    q = con.execute("SELECT term_recorded % 12 <> 0 AS odd, count(*) n, count(*) FILTER (WHERE cause=1) co FROM loans"
                    " WHERE approval_date < DATE '2016-10-01' GROUP BY 1 ORDER BY 1").df()
    past = con.execute("SELECT avg(CASE WHEN date_diff('day', approval_date, exit_date)/30.44 > term_recorded"
                       " THEN 1 ELSE 0 END) FROM loans WHERE cause=1").fetchone()[0]
    return dict(whole_years=dict(n=int(q.n[0]), rate=float(q.co[0] / q.n[0])),
                odd_terms=dict(n=int(q.n[1]), rate=float(q.co[1] / q.n[1])), charged_off_after_recorded_maturity=past)


def study(con, store, dates=("2019-06-30", "2022-06-30", "2024-06-30")) -> dict:
    term = con.execute("SELECT loan_id, term_recorded FROM loans").df().set_index("loan_id")["term_recorded"]
    rows = []
    for t in dates:
        tr, te = training_set(store, years_back(t, 2)), store(t)
        tr, te = tr.assign(term=tr.loan_id.map(term)), te.assign(term=te.loan_id.map(term))
        y, r = te["y12"].astype(int), dict(as_of=t)
        for name, f in (("honest", FEATURES), ("leaky", [*FEATURES, "term"])):
            m = GBM(features=f).fit(tr, tr["y12"].astype(int), tr["w"].to_numpy())
            r[name] = M.auc(y, m.predict(te))
        rows.append(r)
    # the usual tutorial design: resolved loans only, random split, final outcome
    d = con.execute("SELECT * FROM loans WHERE cause IN (1,2) ORDER BY loan_id").df()
    d["log_amount"], d["log_jobs"], d["term"] = np.log(d.amount), np.log1p(d.jobs), d.term_recorded
    static = ["log_amount", "guarantee_pct", "log_jobs", "franchise", "business_age", "program", "sector"]
    a, b = train_test_split(d, test_size=0.25, random_state=0, stratify=d.cause)
    tut = {}
    for name, f in (("without_term", static), ("with_term", [*static, "term"])):
        m = GBM(features=f).fit(a, (a.cause == 1).astype(int))
        tut[name] = M.auc((b.cause == 1).astype(int), m.predict(b))
    return dict(evidence=evidence(con), out_of_time=rows, tutorial=tut,
                mean_honest=float(pd.DataFrame(rows).honest.mean()), mean_leaky=float(pd.DataFrame(rows).leaky.mean()))
