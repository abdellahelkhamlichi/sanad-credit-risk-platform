"""Population stability and actual-versus-expected monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sanad.config import cfg
from sanad.models.metrics import poisson_interval

# What borrowers and loans look like: a shift here means the population has changed.
POPULATION = ["age_months", "log_amount", "guarantee_pct", "log_jobs", "franchise", "business_age", "program", "sector"]
# Rates and trailing segment performance move every month by design, so PSI on them would always raise an alarm.
# The useful question is whether they leave the range seen in training.
MARKET = ["prime_change", "smr_sector", "smr_state", "smr_program", "smr_naics4", "smr_vintage"]


def psi(reference, current, bins=10) -> float:
    """Population stability index. Numeric columns are cut at the deciles of the reference sample."""
    ref, cur = pd.Series(np.asarray(reference)), pd.Series(np.asarray(current))
    if pd.api.types.is_numeric_dtype(ref):
        cuts = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
        r = np.bincount(np.searchsorted(cuts, ref, side="left"), minlength=len(cuts) + 1)
        c = np.bincount(np.searchsorted(cuts, cur, side="left"), minlength=len(cuts) + 1)
    else:
        keys = sorted(set(ref) | set(cur))
        r = ref.value_counts().reindex(keys, fill_value=0).to_numpy()
        c = cur.value_counts().reindex(keys, fill_value=0).to_numpy()
    pr, pc = np.maximum(r / r.sum(), 1e-4), np.maximum(c / c.sum(), 1e-4)
    return float(np.sum((pc - pr) * np.log(pc / pr)))


def level(value: float) -> str:
    m = cfg()["monitoring"]
    return "alert" if value >= m["psi_alert"] else "warning" if value >= m["psi_warning"] else "ok"


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, float]:
    return {c: psi(reference[c], current[c]) for c in POPULATION}


def out_of_range(ranges: dict[str, tuple[float, float]], current: pd.DataFrame) -> dict[str, float]:
    """Share of loans whose market features fall outside the range seen in training."""
    return {c: float(((current[c] < lo) | (current[c] > hi)).mean()) for c, (lo, hi) in ranges.items()}


def training_ranges(train: pd.DataFrame) -> dict[str, tuple[float, float]]:
    return {c: (float(train[c].min()), float(train[c].max())) for c in MARKET}


def actual_vs_expected(actual: int, expected: float) -> dict:
    lo, hi = poisson_interval(int(actual), cfg()["monitoring"]["ae_confidence"])
    ratio = actual / expected if expected else float("nan")
    out = dict(actual=int(actual), expected=float(expected), ratio=float(ratio), low=lo / expected, high=hi / expected)
    out["status"] = "under-predicting" if out["low"] > 1 else "over-predicting" if out["high"] < 1 else "in line"
    return out
