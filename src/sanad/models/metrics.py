"""Validation metrics used by every model."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2, rankdata


def auc(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ks(y, p) -> float:
    o = np.argsort(p)
    y = np.asarray(y)[o]
    return float(np.max(np.abs(np.cumsum(y) / y.sum() - np.cumsum(1 - y) / (1 - y).sum())))


def brier_skill(y, p) -> float:
    """Improvement of the Brier score over predicting the average rate for everybody."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1 - np.mean((y - p) ** 2) / np.mean((y - y.mean()) ** 2))


def capture(y, p, share=0.10) -> float:
    """Share of all events found among the `share` riskiest loans."""
    y = np.asarray(y)
    k = int(np.ceil(len(y) * share))
    return float(y[np.argsort(-np.asarray(p), kind="stable")[:k]].sum() / y.sum())


def auc_gain_ci(y, p_new, p_old, n_boot=200, seed=0) -> tuple[float, float]:
    """Paired bootstrap interval of AUC(new) - AUC(old), resampling events and non-events separately."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    neg = rng.choice(neg, min(len(neg), 40_000), replace=False)
    out = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        out.append(auc(y[i], p_new[i]) - auc(y[i], p_old[i]))
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def poisson_interval(k: int, level=0.95) -> tuple[float, float]:
    a = 1 - level
    return (float(chi2.ppf(a / 2, 2 * k) / 2) if k else 0.0, float(chi2.ppf(1 - a / 2, 2 * k + 2) / 2))


def calibration_table(y, p, bins=10) -> list[dict]:
    y, p = np.asarray(y), np.asarray(p)
    idx = np.minimum((rankdata(p, method="ordinal") - 1) * bins // len(p), bins - 1).astype(int)
    rows = []
    for b in range(bins):
        m = idx == b
        lo, hi = poisson_interval(int(y[m].sum()))
        rows.append(dict(bin=b + 1, n=int(m.sum()), predicted=float(p[m].mean()), observed=float(y[m].mean()),
                         low=lo / m.sum(), high=hi / m.sum()))
    return rows
