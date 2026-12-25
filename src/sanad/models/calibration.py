"""Recalibration on the most recent fully observed year.

The ranking model learns from many years; the *level* of risk moves with the economy, so intercept and slope
are re-estimated on the latest cohort whose outcome is known.
"""

from __future__ import annotations

import numpy as np
import statsmodels.api as sm


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class LogitCalibrator:
    def fit(self, p, y) -> LogitCalibrator:
        r = sm.GLM(np.asarray(y, float), sm.add_constant(logit(p)), family=sm.families.Binomial()).fit()
        self.a, self.b = (float(v) for v in r.params)
        return self

    def predict(self, p):
        return sigmoid(self.a + self.b * logit(p))

    def to_dict(self):
        return dict(a=self.a, b=self.b)

    @classmethod
    def from_dict(cls, d):
        c = cls()
        c.a, c.b = d["a"], d["b"]
        return c
