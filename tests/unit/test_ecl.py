"""ECL arithmetic against numbers worked out by hand."""

import numpy as np
import pandas as pd
import pytest

from sanad.ifrs9.ecl import ECLEngine, discounted_loss, scheduled_balance
from sanad.macro.satellite import Satellite, scenario_path
from sanad.models.lifetime import MAX_AGE, LifeTables, marginal
from sanad.models.severity import PROGRAMS, Severity


def test_discounted_loss_by_hand():
    # two quarters, PD 1% then 2%, loss 1,000, 2% per quarter, mid-quarter flows
    got = discounted_loss(np.array([[0.01, 0.02]]), np.array([[1000.0, 1000.0]]), np.array([0.02]))
    assert got[0] == pytest.approx(10 / 1.02**0.5 + 20 / 1.02**1.5)


def test_competing_risks_by_hand():
    # 10% default and 20% repay each quarter: 0.10, then 0.7 x 0.10, then 0.49 x 0.10
    m = marginal(np.full((1, 3), 0.1), np.full((1, 3), 0.2))
    assert m[0] == pytest.approx([0.1, 0.07, 0.049])


def test_scheduled_balance_known_values():
    assert scheduled_balance(1000, 0.0, 10, 4) == pytest.approx(600)
    assert scheduled_balance(1000, 0.12, 12, 0) == pytest.approx(1000)
    assert scheduled_balance(1000, 0.12, 12, 12) == pytest.approx(0, abs=1e-9)
    # 1,000 at 1% a month over 12 months: instalment 88.85, so 921.15 is left after one month
    assert scheduled_balance(1000, 0.12, 12, 1) == pytest.approx(921.15, abs=0.01)


@pytest.fixture
def engine():
    """Flat 1% quarterly default hazard, no repayment, loss = 50% of the amount, no macro effect."""
    sev = Severity()
    sev.params = {k: 0.0 for k in ("const", "age", "age_sq", "log_amount", "guarantee_pct", *PROGRAMS)}
    sev.max_age = 120
    tab = LifeTables(np.full((6, MAX_AGE), 0.01), np.zeros((6, MAX_AGE)), np.ones(1))
    sat = Satellite(beta=0.0, se=0, lag=1, r2=0, n=0, recent_beta=0, recent_se=0, durbin_watson=2)
    hist = pd.Series([4.2] * 4, index=pd.period_range("2025Q3", periods=4, freq="Q"))
    return ECLEngine(tab, sev, sat, hist, reference_u=4.2, prime=5.25, stage3_pd=0.6)      # 8% a year with the margin


def loan(stage, **kw):
    base = dict(loan_id=1, amount=100_000.0, guarantee_pct=0.75, program="Express", age_months=0.0, term_recorded=24.0,
                pd12=1 - 0.99**4, stage=stage)
    return pd.DataFrame([base | kw])


def test_stage1_is_twelve_months(engine):
    r = engine.run(loan(1)).iloc[0]
    by_hand = sum(0.99**q * 0.01 * 50_000 * 1.02 ** -(q + 0.5) for q in range(4))
    assert r.ecl == pytest.approx(by_hand, rel=1e-6)
    assert r.ecl_net == pytest.approx(by_hand * 0.25, rel=1e-6)


def test_stage2_is_lifetime(engine):
    r = engine.run(loan(2)).iloc[0]
    by_hand = sum(0.99**q * 0.01 * 50_000 * 1.02 ** -(q + 0.5) for q in range(8 + 4))     # 24 months + 4 lag quarters
    assert r.ecl == pytest.approx(by_hand, rel=1e-6)
    assert r.pd_life == pytest.approx(1 - 0.99**12, rel=1e-6)


def test_stage3_uses_observed_rate(engine):
    assert engine.run(loan(3)).iloc[0].ecl == pytest.approx(0.6 * 50_000)


def test_loss_never_exceeds_balance(engine):
    nearly_repaid = loan(1, age_months=23.0)
    bal = scheduled_balance(100_000, 0.08, 24, 23)
    r = engine.run(nearly_repaid).iloc[0]
    assert r.ecl <= bal * (1 - 0.99**4) + 1e-6


def test_worse_scenario_costs_more(engine):
    engine.satellite.beta = 0.35
    r = engine.run(loan(2)).iloc[0]
    assert r.ecl_upside < r.ecl_baseline < r.ecl_adverse < r.ecl_severe
    assert r.ecl_upside < r.ecl < r.ecl_severe


def test_result_does_not_depend_on_chunking(engine):
    df = pd.concat([loan(1 + i % 3, loan_id=i, term_recorded=12.0 * (1 + i % 9)) for i in range(30)], ignore_index=True)
    a, b = engine.run(df, chunk=7), engine.run(df)
    pd.testing.assert_series_equal(a.ecl, b.ecl)


def test_scenario_starts_from_history_and_returns_to_baseline():
    hist = pd.Series([9.0, 5.5])
    p = scenario_path("severe", 40, hist, lag=1)
    assert p[0] == 5.5 and p.max() == 10.0 and p[-1] == 4.2
