"""Lifetime PD: competing-risk life tables, scaled to each loan's 12-month PD.

Two exits compete: charge-off and early repayment. Repayment removes a loan for good, so treating it as
censoring would overstate lifetime losses. For each segment the tables give quarterly hazards by loan age.
A loan-specific factor k moves the charge-off hazard so that the first four quarters add up to its PD.
k fades over the following years, at a speed measured on past cohorts.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

MAX_AGE = 140
SEGMENT_SQL = """(CASE WHEN program = 'Express' THEN 0 ELSE 3 END
                 + CASE WHEN amount <= 50000 THEN 0 WHEN amount <= 350000 THEN 1 ELSE 2 END)"""
SEGMENT_NAMES = ["Express <=50k", "Express 50-350k", "Express >350k", "Other <=50k", "Other 50-350k", "Other >350k"]

TABLE_SQL = f"""
WITH l AS (
  SELECT {SEGMENT_SQL} AS seg, approval_date,
         least(coalesce(exit_date, $until), $until) AS x,
         CASE WHEN exit_date <= $until THEN cause ELSE 0 END AS cause
  FROM loans WHERE approval_date < $until),
a AS (SELECT seg, cause, CAST(floor(date_diff('day', approval_date, x) / 91.32) AS INTEGER) AS last_age FROM l)
SELECT seg, age, count(*) AS at_risk, count(*) FILTER (WHERE cause = 1 AND last_age = age) AS co,
       count(*) FILTER (WHERE cause = 2 AND last_age = age) AS paid
FROM a, unnest(generate_series(0, last_age)) AS t(age) GROUP BY ALL ORDER BY ALL
"""


def segment(df: pd.DataFrame) -> np.ndarray:
    return (np.where(df["program"] == "Express", 0, 3)
            + np.digitize(df["amount"], [50_000, 350_000], right=True)).astype(int)


@dataclass
class LifeTables:
    co: np.ndarray        # [segment, age in quarters]
    paid: np.ndarray
    fade: np.ndarray      # exponent applied to k in year 1, 2, 3, ... after the reporting date

    @classmethod
    def fit(cls, con: duckdb.DuckDBPyConnection, until, fade=None) -> LifeTables:
        d = con.execute(TABLE_SQL, {"until": pd.Timestamp(until).date()}).df()
        out = {}
        for c in ("co", "paid"):
            m = np.zeros((6, MAX_AGE))
            for s in range(6):
                x = d[d.seg == s].set_index("age").reindex(range(MAX_AGE), fill_value=0)
                w = np.ones(5)
                num = np.convolve(np.pad(x[c].to_numpy(float), 2), w, "valid")
                den = np.convolve(np.pad(x["at_risk"].to_numpy(float), 2), w, "valid")
                h = np.divide(num, den, out=np.zeros(MAX_AGE), where=den > 0)
                ok = np.flatnonzero(x["at_risk"].to_numpy() >= 500)
                last = int(ok.max()) if len(ok) else 0
                tail = slice(max(0, last - 7), last + 1)         # beyond reliable data: average of the last 8 quarters
                h[last + 1:] = x[c].to_numpy(float)[tail].sum() / max(x["at_risk"].to_numpy(float)[tail].sum(), 1)
                m[s] = h
            out[c] = m
        return cls(out["co"], out["paid"], np.ones(1) if fade is None else np.asarray(fade, float))

    def curves(self, seg, age_q, horizon):
        idx = np.minimum(np.asarray(age_q)[:, None] + np.arange(horizon)[None, :], MAX_AGE - 1)
        s = np.asarray(seg)[:, None]
        return self.co[s, idx], self.paid[s, idx]

    def exponents(self, horizon) -> np.ndarray:
        year = np.arange(horizon) // 4
        return self.fade[np.minimum(year, len(self.fade) - 1)]

    def solve_k(self, h_co, h_paid, pd12) -> np.ndarray:
        """Find k so that the four-quarter cumulative charge-off incidence equals pd12."""
        k = np.asarray(pd12) / np.maximum(cumulative(h_co[:, :4], h_paid[:, :4])[:, -1], 1e-9)
        for _ in range(12):
            c = cumulative(np.minimum(h_co[:, :4] * k[:, None], 0.95), h_paid[:, :4])[:, -1]
            k = k * np.asarray(pd12) / np.maximum(c, 1e-12)
        return k

    def marginal(self, seg, age_q, pd12, horizon, multiplier=None, ignore_prepayment=False) -> np.ndarray:
        """Probability of charge-off in each future quarter, seen from today."""
        hc, hp = self.curves(seg, age_q, max(horizon, 4))
        k = self.solve_k(hc, hp, pd12)
        h = hc * k[:, None] ** self.exponents(hc.shape[1])[None, :]
        if multiplier is not None:
            h = h * np.asarray(multiplier)[None, : h.shape[1]]
        h = np.minimum(h, 0.95)[:, :horizon]
        return marginal(h, np.zeros_like(h) if ignore_prepayment else hp[:, :horizon])

    def to_dict(self):
        return dict(co=self.co.tolist(), paid=self.paid.tolist(), fade=self.fade.tolist())

    @classmethod
    def from_dict(cls, d):
        return cls(np.array(d["co"]), np.array(d["paid"]), np.array(d["fade"]))


def marginal(h_co: np.ndarray, h_paid: np.ndarray) -> np.ndarray:
    alive = np.cumprod(np.clip(1 - h_co - h_paid, 0, 1), axis=1)
    alive = np.concatenate([np.ones((len(h_co), 1)), alive[:, :-1]], axis=1)
    return alive * h_co


def cumulative(h_co, h_paid):
    return np.cumsum(marginal(h_co, h_paid), axis=1)


def estimate_fade(con, cohorts: list[tuple[str, pd.DataFrame, np.ndarray]], until, years=5) -> dict:
    """How long does today's risk ranking last? For past cohorts, regress log(actual/expected) by PD decile on
    log k, for each year after scoring. A slope of 1 means the ranking still holds in full; 0 means it is gone."""
    acc = {y: [] for y in range(years)}
    for t, df, p in cohorts:
        tab = LifeTables.fit(con, t)
        seg, age = segment(df), (df["age_months"] / 3).astype(int).to_numpy()
        hc, hp = tab.curves(seg, age, 4 * years)
        lk = np.log(tab.solve_k(hc, hp, p))
        ex = con.execute("SELECT loan_id, exit_date, cause FROM loans").df().set_index("loan_id").loc[df["loan_id"]]
        months = ((pd.to_datetime(ex.exit_date) - pd.Timestamp(t)).dt.days / 30.44).to_numpy()
        cause = ex.cause.to_numpy()
        dec = pd.qcut(pd.Series(lk).rank(method="first"), 10, labels=False).to_numpy()
        for y in range(years):
            if pd.Timestamp(t) + pd.DateOffset(years=y + 1) > pd.Timestamp(until):
                continue
            alive = ~(months <= 12 * y)          # NaN (still live) stays True
            co = alive & (cause == 1) & (months <= 12 * (y + 1))
            e = cumulative(hc[:, 4 * y: 4 * y + 4], hp[:, 4 * y: 4 * y + 4])[:, -1]
            for d in range(10):
                m = alive & (dec == d)
                acc[y].append((float(lk[m].mean()), co[m].sum(), e[m].sum()))
    slopes = []
    for y in range(years):
        a = np.array([r for r in acc[y] if r[1] >= 5])
        slopes.append(float(np.polyfit(a[:, 0], np.log(a[:, 1] / a[:, 2]), 1, w=np.sqrt(a[:, 1]))[0]))
    fade = np.clip(np.array(slopes) / slopes[0], 0, 1)
    return dict(slopes=slopes, fade=np.minimum.accumulate(fade).tolist())
