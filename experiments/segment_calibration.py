"""Rejected idea: recalibrate each size/program segment separately on the latest cohort.

Rule fixed beforehand: choose on the 2015-2019 folds, then read the later folds once.
Result: on 2015-2019 the dollar error gets worse (see docs/validation_report.md), so the idea is not adopted, even though it
would have helped after 2020. Adopting it because of the later years would be choosing on the test set.
"""

import json

import numpy as np
import pandas as pd

from sanad.config import cfg, path
from sanad.data import warehouse
from sanad.models import lifetime, pd_model
from sanad.models.calibration import logit, sigmoid
from sanad.models.severity import Severity, charge_offs

PRIOR = 50


def log_loss(y, p):
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main():
    con = warehouse.connect(read_only=True)
    store, rows = pd_model.SnapshotStore(con), []
    for t in cfg()["pd"]["backtest_dates"]:
        m, te, ca = pd_model.fit_at(store, t, "gbm"), store(t), store(pd_model.years_back(t, 1))
        y, p = te["y12"].astype(int).to_numpy(), m.predict(te)
        observed = np.bincount(lifetime.segment(ca), ca["y12"].astype(int), 6)
        expected = np.bincount(lifetime.segment(ca), m.predict(ca), 6)
        q = sigmoid(logit(p) + np.log((observed + PRIOR) / (expected + PRIOR))[lifetime.segment(te)])
        sev = Severity().fit(charge_offs(con, until=pd.Timestamp(t).date()))
        loss = sev.predict(te.assign(age_months=te["age_months"] + 6)) * te["amount"].to_numpy()
        rows.append({"as_of": t, "logloss_global": log_loss(y, p), "logloss_segment": log_loss(y, q),
                     "dollar_error_global": abs(np.log((p * loss).sum() / te["loss12"].sum())),
                     "dollar_error_segment": abs(np.log((q * loss).sum() / te["loss12"].sum()))})
    d = pd.DataFrame(rows)
    dev = d.as_of < "2020"
    out = {"by_year": rows, "chosen_on_2015_2019": d[dev].drop(columns="as_of").mean().to_dict(),
           "later_years": d[~dev].drop(columns="as_of").mean().to_dict(), "adopted": False}
    path("artifacts", "evidence", "experiment_segment_calibration.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("chosen_on_2015_2019", "later_years")}, indent=1))


if __name__ == "__main__":
    main()
