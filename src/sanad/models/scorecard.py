"""Points-based scorecard: supervised binning, weight of evidence, logistic regression.

Plain enough to be read by a credit officer, and exportable as JSON: the web demo scores loans with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sanad.features import CATEGORICAL, NUMERIC

BASE_SCORE, BASE_ODDS, PDO = 600, 50, 20      # 600 points = 50:1 good/bad odds; +20 points doubles the odds
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)


@dataclass
class Scorecard:
    max_bins: int = 6
    min_bin_share: float = 0.03
    numeric: list[str] = field(default_factory=lambda: list(NUMERIC))
    categorical: list[str] = field(default_factory=lambda: list(CATEGORICAL))

    def _bin(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in self.numeric:
            out[c] = np.searchsorted(self.edges[c], df[c].to_numpy(float), side="left")
        for c in self.categorical:
            out[c] = df[c].map(self.levels[c]).fillna(-1).astype(int).to_numpy()
        return pd.DataFrame(out, index=df.index)

    def _woe(self, bins: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.numeric + self.categorical:
            w = np.append(self.woe[c], 0.0)       # index -1: unseen category gets neutral evidence
            cols.append(w[bins[c].to_numpy()])
        return np.column_stack(cols)

    def fit(self, df: pd.DataFrame, y, w=None) -> Scorecard:
        y = np.asarray(y, int)
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        self.edges, self.levels, self.woe, self.iv = {}, {}, {}, {}
        for c in self.numeric:
            t = DecisionTreeClassifier(max_leaf_nodes=self.max_bins, min_weight_fraction_leaf=self.min_bin_share)
            t.fit(df[[c]].to_numpy(float), y, sample_weight=w)
            self.edges[c] = np.sort(t.tree_.threshold[t.tree_.feature >= 0]).tolist()
        for c in self.categorical:
            self.levels[c] = {k: i for i, k in enumerate(sorted(df[c].unique()))}
        bins = self._bin(df)
        bad_all, good_all = w[y == 1].sum(), w[y == 0].sum()
        for c in bins:
            k = (len(self.edges[c]) + 1) if c in self.edges else len(self.levels[c])
            bad = np.bincount(bins[c], w * (y == 1), k) + 0.5
            good = np.bincount(bins[c], w * (y == 0), k) + 0.5
            pb, pg = bad / bad_all, good / good_all
            self.woe[c] = np.log(pg / pb).tolist()               # positive = safer than average
            self.iv[c] = float(np.sum((pg - pb) * np.log(pg / pb)))
        m = LogisticRegression(C=1.0, max_iter=500).fit(self._woe(bins), y, sample_weight=w)
        self.coef, self.intercept = (-m.coef_[0]).tolist(), float(-m.intercept_[0])
        return self

    def log_odds_good(self, df: pd.DataFrame) -> np.ndarray:
        return self._woe(self._bin(df)) @ np.asarray(self.coef) + self.intercept

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(self.log_odds_good(df)))

    def points(self, df: pd.DataFrame) -> np.ndarray:
        return np.round(OFFSET + FACTOR * self.log_odds_good(df))

    def reasons(self, df: pd.DataFrame, top=3) -> list[list[dict]]:
        """Largest contributions to risk, in points lost against the average loan."""
        cols = self.numeric + self.categorical
        contrib = -FACTOR * self._woe(self._bin(df)) * np.asarray(self.coef)
        return [[dict(feature=cols[j], points_lost=round(float(row[j]), 1))
                 for j in np.argsort(-row)[:top] if row[j] > 0.5] for row in contrib]

    def to_dict(self) -> dict:
        return dict(numeric=self.numeric, categorical=self.categorical, edges=self.edges, levels=self.levels,
                    woe=self.woe, iv=self.iv, coef=self.coef, intercept=self.intercept,
                    scale=dict(offset=OFFSET, factor=FACTOR))

    @classmethod
    def from_dict(cls, d: dict) -> Scorecard:
        s = cls(numeric=d["numeric"], categorical=d["categorical"])
        for k in ("edges", "levels", "woe", "iv", "coef", "intercept"):
            setattr(s, k, d[k])
        return s
