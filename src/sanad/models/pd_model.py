"""12-month PD: training design, walk-forward backtest and champion selection.

Standing on date T, only outcomes observed by T may be used:

    train snapshots  <= T - 24 months     (outcomes known by T - 12)
    calibration       = T - 12 months     (outcome known exactly at T)
    prediction        = T                 (outcome observed 12 months later, never seen by the model)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sanad.config import cfg
from sanad.features import snapshot
from sanad.models import metrics as M
from sanad.models.calibration import LogitCalibrator
from sanad.models.gbm import GBM
from sanad.models.scorecard import Scorecard

KINDS = {"scorecard": Scorecard, "gbm": GBM}


@dataclass
class PDModel:
    kind: str
    ranker: Scorecard | GBM
    calibrator: LogitCalibrator
    as_of: str
    train_window: tuple[str, str]
    n_train: int
    n_events: int

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict(self.ranker.predict(df))

    def to_dict(self) -> dict:
        return dict(kind=self.kind, ranker=self.ranker.to_dict(), calibrator=self.calibrator.to_dict(),
                    as_of=self.as_of, train_window=self.train_window, n_train=self.n_train, n_events=self.n_events)

    @classmethod
    def from_dict(cls, d: dict) -> PDModel:
        return cls(d["kind"], KINDS[d["kind"]].from_dict(d["ranker"]), LogitCalibrator.from_dict(d["calibrator"]),
                   d["as_of"], tuple(d["train_window"]), d["n_train"], d["n_events"])


class SnapshotStore:
    """Caches yearly snapshots in memory."""

    def __init__(self, con):
        self.con, self._c = con, {}

    def __call__(self, t) -> pd.DataFrame:
        t = str(pd.Timestamp(t).date())
        if t not in self._c:
            self._c[t] = snapshot(self.con, t)
        return self._c[t]


def years_back(t, n) -> str:
    return str((pd.Timestamp(t) - pd.DateOffset(years=n)).date())


def training_set(store, last) -> pd.DataFrame:
    """All yearly snapshots up to `last`; every event is kept, non-events are sampled and re-weighted."""
    c, rate = cfg(), cfg()["pd"]["good_sampling_rate"]
    rng = np.random.default_rng(c["seed"])
    parts = []
    for t in pd.date_range(c["pd"]["first_snapshot"], last, freq=pd.DateOffset(years=1)):
        s = store(t)
        keep = (s["y12"] == 1).to_numpy() | (rng.random(len(s)) < rate)
        s = s[keep].copy()
        s["w"] = np.where(s["y12"] == 1, 1.0, 1 / rate)
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def fit_at(store, t, kind: str) -> PDModel:
    train_last, calib_t = years_back(t, 2), years_back(t, 1)
    tr, ca = training_set(store, train_last), store(calib_t)
    ranker = KINDS[kind]().fit(tr, tr["y12"].astype(int), tr["w"].to_numpy())
    cal = LogitCalibrator().fit(ranker.predict(ca), ca["y12"].astype(int))
    return PDModel(kind, ranker, cal, str(pd.Timestamp(t).date()), (cfg()["pd"]["first_snapshot"], train_last),
                   len(tr), int(tr["y12"].sum()))


def evaluate(y, p) -> dict:
    y = np.asarray(y, int)
    lo, hi = M.poisson_interval(int(y.sum()))
    exp = float(np.sum(p))
    return dict(n=len(y), events=int(y.sum()), observed=float(y.mean()), predicted=float(np.mean(p)),
                auc=M.auc(y, p), ks=M.ks(y, p), capture10=M.capture(y, p), brier_skill=M.brier_skill(y, p),
                ae=float(y.sum() / exp), ae_low=lo / exp, ae_high=hi / exp)


def backtest(store, on_fold=None) -> tuple[list[dict], dict]:
    folds = []
    for t in cfg()["pd"]["backtest_dates"]:
        te = store(t)
        y = te["y12"].astype(int).to_numpy()
        row, preds = dict(as_of=t), {}
        for kind in KINDS:
            m = fit_at(store, t, kind)
            preds[kind] = m.predict(te)
            row[kind] = evaluate(y, preds[kind])
        row["auc_gain"] = row["gbm"]["auc"] - row["scorecard"]["auc"]
        row["auc_gain_ci"] = M.auc_gain_ci(y, preds["gbm"], preds["scorecard"])
        folds.append(row)
        if on_fold:
            on_fold(t, te, preds, row)
    rule = cfg()["pd"]["promotion"]
    gains = np.array([f["auc_gain"] for f in folds])
    won = float(np.mean([f["auc_gain_ci"][0] > 0 for f in folds]))
    ok = bool(gains.mean() >= rule["min_mean_auc_gain"] and won >= rule["min_share_of_years_won"])
    return folds, dict(mean_auc_gain=float(gains.mean()), share_years_won=won, rule=rule,
                       champion="gbm" if ok else "scorecard")
