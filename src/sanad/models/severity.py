"""Loss severity: share of the original loan amount that is charged off, given a charge-off.

A fractional logit (Papke & Wooldridge). The source reports the *gross* charge-off: later recoveries are not
published, so severity is an upper estimate. The SBA guarantee is applied afterwards, in the ECL engine.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

PROGRAMS = ["Preferred", "General", "Small loan", "Community", "Patriot", "Other"]    # reference: Express


def design(df: pd.DataFrame) -> pd.DataFrame:
    a = df["age_months"].to_numpy(float) / 12
    x = pd.DataFrame({"const": 1.0, "age": a, "age_sq": a**2, "log_amount": np.log(df["amount"].to_numpy(float)) - 12,
                      "guarantee_pct": df["guarantee_pct"].to_numpy(float) - 0.75}, index=df.index)
    for p in PROGRAMS:
        x[p] = (df["program"] == p).astype(float)
    return x


def charge_offs(con: duckdb.DuckDBPyConnection, until=None, after=None) -> pd.DataFrame:
    df = con.execute(
        "SELECT date_diff('day', approval_date, exit_date)/30.44 AS age_months, amount, guarantee_pct, program,"
        " loss_amount, least(loss_amount/amount, 1) AS lro, exit_date FROM loans WHERE cause = 1"
        " AND loss_amount > 0 AND exit_date <= coalesce($until, DATE '2100-01-01')"
        " AND exit_date > coalesce($after, DATE '1900-01-01') ORDER BY loan_id",
        {"until": until, "after": after}).df()
    return df


class Severity:
    def fit(self, df: pd.DataFrame) -> Severity:
        r = sm.GLM(df["lro"], design(df), family=sm.families.Binomial()).fit(cov_type="HC1")
        self.params = {k: float(v) for k, v in r.params.items()}
        self.max_age = float(df["age_months"].quantile(0.99))      # no extrapolation of the age curve
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        x = design(df.assign(age_months=df["age_months"].clip(upper=self.max_age)))
        return 1 / (1 + np.exp(-x.to_numpy() @ np.array([self.params[c] for c in x.columns])))

    def parts(self, df: pd.DataFrame) -> tuple[np.ndarray, float, float]:
        """Linear predictor without age, plus the two age coefficients: lets the ECL engine move age forward."""
        x = design(df.assign(age_months=0.0))
        return x.to_numpy() @ np.array([self.params[c] for c in x.columns]), self.params["age"], self.params["age_sq"]

    def to_dict(self) -> dict:
        return dict(params=self.params, max_age=self.max_age)

    @classmethod
    def from_dict(cls, d) -> Severity:
        s = cls()
        s.params, s.max_age = d["params"], d["max_age"]
        return s


def evaluate(test: pd.DataFrame, model: Severity, train: pd.DataFrame) -> dict:
    p, y, amt = model.predict(test), test["lro"].to_numpy(), test["amount"].to_numpy()
    flat = np.full(len(test), train["lro"].mean())
    out = dict(n=len(test), mean_actual=float(y.mean()), mean_predicted=float(p.mean()),
               mae=float(np.abs(y - p).mean()), mae_flat=float(np.abs(y - flat).mean()),
               dollars_actual=float((y * amt).sum()), dollars_predicted=float((p * amt).sum()),
               dollars_flat=float((flat * amt).sum()))
    b = pd.cut(test["age_months"] / 12, [0, 1, 2, 3, 4, 5, 6, 8, 10, 20], labels=False)
    g = pd.DataFrame({"b": b, "y": y, "p": p, "age": test["age_months"] / 12}).groupby("b").agg(
        age=("age", "mean"), actual=("y", "mean"), predicted=("p", "mean"), n=("y", "size"))
    out["by_age"] = g.reset_index(drop=True).to_dict("records")
    return out
