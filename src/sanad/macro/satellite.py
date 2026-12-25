"""Macro satellite: how charge-off intensity moves with unemployment.

Step 1 removes the ageing of the book. For each quarter we compare actual charge-offs with what the average
hazard-by-age curve would give: index = actual / expected.
Step 2 regresses log(index) on lagged unemployment with quarter-of-year effects, separately for

* 2001-2011, which contains the financial crisis: strong link, used as the stress sensitivity;
* 2012 to today: no measurable link. This is reported, not hidden: unemployment does not help to *forecast*
  charge-offs in calm years, and the baseline scenario therefore leans on recent experience.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

from sanad.config import cfg, path
from sanad.data import macro

EXPOSURE_SQL = """
WITH l AS (
  SELECT year(approval_date)*4 + quarter(approval_date) - 1 AS s,
         year(coalesce(exit_date, data_as_of))*4 + quarter(coalesce(exit_date, data_as_of)) - 1 AS e,
         cause, coalesce(exit_date, data_as_of) AS x FROM loans)
SELECT q, q - s AS age_q, count(*) AS at_risk, count(*) FILTER (WHERE cause = 1 AND e = q) AS charge_offs,
       count(*) FILTER (WHERE cause = 2 AND e = q) AS payoffs
FROM l, unnest(generate_series(s, e)) AS t(q) GROUP BY ALL ORDER BY q, age_q
"""


def exposure(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.execute(EXPOSURE_SQL).df()
    df["quarter"] = pd.PeriodIndex([f"{q // 4}Q{q % 4 + 1}" for q in df.q], freq="Q")
    return df


def crisis_exposure() -> pd.DataFrame:
    df = pd.read_csv(path("reference", "crisis_exposure.csv"))
    df["quarter"] = pd.PeriodIndex(df["quarter"], freq="Q")
    return df


def intensity_index(exp: pd.DataFrame, first: str, last: str) -> pd.DataFrame:
    x = exp[(exp.quarter >= first) & (exp.quarter <= last) & exp.age_q.between(3, 40)].copy()
    h = x.groupby("age_q")[["charge_offs", "at_risk"]].sum()
    x["expected"] = x.at_risk * x.age_q.map(h.charge_offs / h.at_risk)
    g = x.groupby("quarter")[["charge_offs", "expected"]].sum()
    g["index"] = (g.charge_offs + 0.5) / (g.expected + 0.5)
    return g


@dataclass
class Satellite:
    beta: float             # change in log intensity per percentage point of unemployment
    se: float
    lag: int
    r2: float
    n: int
    recent_beta: float
    recent_se: float
    durbin_watson: float

    def multiplier(self, unemployment, reference: float, scale: float = 1.0):
        """Charge-off intensity relative to the calibration year, given lagged unemployment."""
        return np.exp(scale * self.beta * (np.asarray(unemployment, float) - reference))


def _ols(index: pd.DataFrame, lag: int):
    u = macro.quarterly()["unrate"]
    x = pd.DataFrame({"const": 1.0, "u": u.reindex(index.index - lag).to_numpy()}, index=index.index)
    for q in (2, 3, 4):
        x[f"q{q}"] = (index.index.quarter == q).astype(float)
    return sm.OLS(np.log(index["index"]), x).fit(cov_type="HAC", cov_kwds={"maxlags": 4})


def indices(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame]:
    old = intensity_index(crisis_exposure(), "2001Q1", "2011Q4")
    new = intensity_index(exposure(con), "2012Q1", str(pd.Period(cfg()["data_as_of"], "Q")))
    lo, hi = (pd.Period(q, "Q") for q in cfg()["macro"]["excluded_quarters"])
    new["excluded"] = (new.index >= lo) & (new.index <= hi)
    return old, new


def fit(old: pd.DataFrame, new: pd.DataFrame) -> Satellite:
    lag = cfg()["macro"]["unemployment_lag_quarters"]
    r, n = _ols(old, lag), _ols(new[~new.excluded], lag)
    return Satellite(beta=float(r.params["u"]), se=float(r.bse["u"]), lag=lag, r2=float(r.rsquared), n=len(old),
                     recent_beta=float(n.params["u"]), recent_se=float(n.bse["u"]),
                     durbin_watson=float(sm.stats.durbin_watson(r.resid)))


def out_of_time(new: pd.DataFrame, sat: Satellite) -> dict:
    """One-year-ahead test on 2013+: does adding unemployment beat repeating last year's value?"""
    u, z = macro.quarterly()["unrate"], np.log(new["index"])
    rows = []
    for q in new.index[4:]:
        if new.excluded[q] or new.excluded[q - 4]:
            continue
        du = u[q - sat.lag] - u[q - 4 - sat.lag]
        rows.append((abs(z[q] - z[q - 4]), abs(z[q] - z[q - 4] - sat.beta * du)))
    a = np.array(rows)
    return dict(n=len(a), mae_persistence=float(a[:, 0].mean()), mae_with_unemployment=float(a[:, 1].mean()))


def scenario_path(name: str, horizon: int, history: pd.Series, lag: int) -> np.ndarray:
    """Lagged unemployment for the next `horizon` quarters: known history first, then the scenario, then a
    linear return to the baseline value."""
    s = cfg()["scenarios"]
    path_, base = list(s[name]["unemployment"]), s["baseline"]["unemployment"][-1]
    rev = cfg()["macro"]["mean_reversion_quarters"]
    path_ += [path_[-1] + (base - path_[-1]) * k / rev for k in range(1, rev + 1)]
    full = list(history.iloc[-lag:]) + path_ if lag else path_
    full += [base] * max(0, horizon - len(full))
    return np.array(full[:horizon])
