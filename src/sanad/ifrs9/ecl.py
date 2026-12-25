"""Expected credit loss engine.

    ECL = sum over scenarios w_s * sum over quarters t of  PD_s(t) x Loss(t) x DF(t)

Loss(t) = original amount x severity(age at t), never above today's scheduled balance.
Stage 1 sums the first four quarters, stage 2 the remaining life, stage 3 uses the observed charge-off rate of
loans in the same situation, with no discounting.
Net ECL deducts the SBA guarantee, which is integral to the loan terms (IFRS 9 B5.5.55).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sanad.config import cfg
from sanad.macro.satellite import Satellite, scenario_path
from sanad.models.lifetime import LifeTables, segment
from sanad.models.severity import Severity


def scheduled_balance(amount, annual_rate, term_months, age_months) -> np.ndarray:
    """Outstanding principal of a level-instalment loan."""
    r = np.asarray(annual_rate, float) / 12
    n = np.maximum(np.asarray(term_months, float), 1)
    t = np.clip(np.asarray(age_months, float), 0, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(r > 0, 1 - ((1 + r) ** t - 1) / ((1 + r) ** n - 1), 1 - t / n)
    return np.asarray(amount, float) * np.clip(b, 0, 1)


def discounted_loss(marginal_pd, loss, quarterly_rate) -> np.ndarray:
    """Sum of PD x loss x discount factor, cash flow at mid-quarter."""
    q = np.arange(marginal_pd.shape[1]) + 0.5
    df = (1 + np.asarray(quarterly_rate)[:, None]) ** -q[None, :]
    return (marginal_pd * loss * df).sum(axis=1)


@dataclass
class ECLEngine:
    tables: LifeTables
    severity: Severity
    satellite: Satellite
    history: pd.Series           # quarterly unemployment up to the reporting date
    reference_u: float           # average lagged unemployment during the calibration year
    prime: float
    stage3_pd: float = 1.0
    beta_scale: float = 1.0

    def multipliers(self, scenario: str, horizon: int) -> np.ndarray:
        u = scenario_path(scenario, horizon, self.history, self.satellite.lag)
        return self.satellite.multiplier(u, self.reference_u, self.beta_scale)

    def forward_factor(self) -> float:
        """Probability-weighted change in intensity over the next year: makes the stage 2 test forward-looking."""
        return float(sum(s["weight"] * self.multipliers(n, 4).mean() for n, s in cfg()["scenarios"].items()))

    def horizon(self, df: pd.DataFrame) -> np.ndarray:
        lag = cfg()["ifrs9"]["chargeoff_lag_quarters"]
        rem = np.ceil((df["term_recorded"] - df["age_months"]).clip(lower=0) / 3).to_numpy(int)
        return np.clip(rem + lag, 4, 120)

    def run(self, df: pd.DataFrame, chunk=20_000) -> pd.DataFrame:
        """df needs: loan_id, amount, guarantee_pct, program, age_months, term_recorded, pd12, stage."""
        order = np.argsort(self.horizon(df), kind="stable")       # similar horizons together: smaller arrays
        parts = [self._chunk(df.iloc[order[i: i + chunk]]) for i in range(0, len(df), chunk)]
        return pd.concat(parts).loc[df.index]

    def _chunk(self, d: pd.DataFrame) -> pd.DataFrame:
        hz = self.horizon(d)
        h = int(hz.max())
        amt, stage = d["amount"].to_numpy(float), d["stage"].to_numpy()
        rate = np.full(len(d), (self.prime + 100 * cfg()["ifrs9"]["discount_margin"]) / 100)
        age_q = (d["age_months"] / 3).astype(int).to_numpy()
        ead = scheduled_balance(amt, rate, d["term_recorded"], d["age_months"])
        base, b1, b2 = self.severity.parts(d)
        a = np.minimum(d["age_months"].to_numpy()[:, None] + 3 * (np.arange(h)[None, :] + 0.5), self.severity.max_age) / 12
        loss = amt[:, None] / (1 + np.exp(-(base[:, None] + b1 * a + b2 * a * a)))
        s3 = stage == 3
        cap = np.where(s3 | (ead <= 0), amt, ead)                 # matured loans have no scheduled balance left
        loss = np.minimum(loss, cap[:, None])
        alive = np.arange(h)[None, :] < hz[:, None]
        life = np.where((stage == 1)[:, None], np.arange(h)[None, :] < 4, alive)
        out = pd.DataFrame({"ead": np.where(s3, loss[:, 0], ead)}, index=d.index)
        tot12 = np.zeros(len(d))
        total = np.zeros(len(d))
        for name, sc in cfg()["scenarios"].items():
            m = self.tables.marginal(segment(d), age_q, d["pd12"].to_numpy(), h, self.multipliers(name, h)) * alive
            e = np.where(s3, self.stage3_pd * loss[:, 0], discounted_loss(m * life, loss, rate / 4))
            out[f"ecl_{name}"] = e
            if name == "baseline":
                out["pd_life"] = np.where(s3, self.stage3_pd, m.sum(axis=1))
            total += sc["weight"] * e
            tot12 += sc["weight"] * np.where(s3, self.stage3_pd * loss[:, 0], discounted_loss(m[:, :4], loss[:, :4], rate / 4))
        out["ecl12"], out["ecl"] = tot12, total
        out["ecl_net"] = total * (1 - d["guarantee_pct"].to_numpy())
        return out
