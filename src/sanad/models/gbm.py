"""LightGBM challenger with monotone constraints where credit logic gives an unambiguous sign."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from sanad.features import CATEGORICAL, FEATURES

MONOTONE = {"smr_sector": 1, "smr_state": 1, "smr_program": 1, "smr_naics4": 1, "prime_change": 1}
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=400, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=127, verbose=-1, num_threads=0,
              deterministic=True, force_row_wise=True)


class GBM:
    def __init__(self, rounds=250, seed=42, features: list[str] | None = None):
        self.rounds, self.seed, self.features = rounds, seed, features or FEATURES

    def _x(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[self.features].copy()
        for c in set(CATEGORICAL) & set(self.features):
            x[c] = pd.Categorical(x[c], categories=self.levels[c])
        return x

    def fit(self, df: pd.DataFrame, y, w=None) -> GBM:
        self.levels = {c: sorted(df[c].unique()) for c in CATEGORICAL if c in self.features}
        mono = [MONOTONE.get(f, 0) for f in self.features]
        d = lgb.Dataset(self._x(df), np.asarray(y), weight=w, free_raw_data=True)
        self.booster = lgb.train({**PARAMS, "seed": self.seed, "monotone_constraints": mono}, d, self.rounds)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self._x(df))

    def contributions(self, df: pd.DataFrame) -> np.ndarray:
        """TreeSHAP values in log-odds, one column per feature (last column, the base value, removed)."""
        return self.booster.predict(self._x(df), pred_contrib=True)[:, :-1]

    def reasons(self, df: pd.DataFrame, top=3) -> list[list[dict]]:
        return [[dict(feature=self.features[j], risk_multiplier=round(float(np.exp(row[j])), 2))
                 for j in np.argsort(-row)[:top] if row[j] > 0.02] for row in self.contributions(df)]

    def to_dict(self) -> dict:
        return dict(rounds=self.rounds, seed=self.seed, features=self.features, levels=self.levels,
                    model=self.booster.model_to_string())

    @classmethod
    def from_dict(cls, d: dict) -> GBM:
        g = cls(d["rounds"], d["seed"], d["features"])
        g.levels, g.booster = d["levels"], lgb.Booster(model_str=d["model"])
        return g
