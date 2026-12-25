import numpy as np
import pandas as pd
import pytest

from sanad import features
from sanad.ifrs9 import staging
from sanad.models import metrics as M
from sanad.models.calibration import LogitCalibrator, sigmoid
from sanad.models.gbm import GBM
from sanad.models.lifetime import MAX_AGE, LifeTables, cumulative
from sanad.models.scorecard import Scorecard
from sanad.monitoring import drift


def test_auc_by_hand():
    assert M.auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert M.auc([0, 1], [0.5, 0.5]) == 0.5


def test_poisson_interval_reference_values():
    lo, hi = M.poisson_interval(10)            # textbook exact interval: 4.795 - 18.39
    assert (lo, hi) == (pytest.approx(4.795, abs=1e-3), pytest.approx(18.390, abs=1e-3))


def test_psi_zero_for_same_and_by_hand():
    x = np.arange(1000.0)
    assert drift.psi(x, x) == pytest.approx(0, abs=1e-12)
    a, b = ["a"] * 50 + ["b"] * 50, ["a"] * 70 + ["b"] * 30
    assert drift.psi(a, b) == pytest.approx(0.2 * np.log(1.4) - 0.2 * np.log(0.6))


def test_calibrator_recovers_shift():
    rng = np.random.default_rng(0)
    z = rng.normal(-3, 1, 200_000)
    y = rng.random(len(z)) < sigmoid(0.7 + 0.9 * z)
    c = LogitCalibrator().fit(sigmoid(z), y)
    assert c.a == pytest.approx(0.7, abs=0.1) and c.b == pytest.approx(0.9, abs=0.04)


def test_life_table_factor_reproduces_the_pd():
    rng = np.random.default_rng(1)
    t = LifeTables(rng.uniform(0.001, 0.01, (6, MAX_AGE)), rng.uniform(0.01, 0.05, (6, MAX_AGE)), np.array([1, 0.5]))
    pd12 = rng.uniform(0.001, 0.2, 50)
    m = t.marginal(rng.integers(0, 6, 50), rng.integers(0, 40, 50), pd12, 20)
    np.testing.assert_allclose(m[:, :4].sum(1), pd12, rtol=1e-4)
    assert (m.sum(1) <= 1).all()


def test_ignoring_repayment_overstates_lifetime_pd():
    hc, hp = np.full((1, 40), 0.005), np.full((1, 40), 0.04)
    assert cumulative(hc, hp)[0, -1] < 0.6 * cumulative(hc, 0 * hp)[0, -1]


def test_staging_rules():
    s = staging.allocate([0.01, 0.02, 0.011, 0.04, 0.01, 0.01], [0.01, 0.01, 0.008, 0.04, 0.01, 0.01],
                         [-5, -5, -5, -5, 10, 10], [False, False, False, False, True, False])
    #         no change | doubled | +0.3 pt only | above backstop | matured, irregular term | matured, regular term
    assert s.tolist() == [1, 2, 1, 2, 3, 2]


@pytest.fixture(scope="module")
def data(con):
    return pd.concat([features.snapshot(con, t) for t in ("2015-06-30", "2016-06-30", "2017-06-30")], ignore_index=True)


@pytest.mark.parametrize("cls", [Scorecard, GBM])
def test_model_round_trip(cls, data):
    m = cls().fit(data, data["y12"].astype(int))
    again = cls.from_dict(m.to_dict())
    np.testing.assert_allclose(m.predict(data), again.predict(data), rtol=1e-9)
    assert M.auc(data["y12"].astype(int), m.predict(data)) > 0.6


def test_scorecard_points_scale(data):
    m = Scorecard().fit(data, data["y12"].astype(int))
    p, pts = m.predict(data), m.points(data)
    odds = (1 - p) / p
    i, j = np.argmin(np.abs(odds - 50)), np.argmin(np.abs(odds - 100))
    assert pts[j] - pts[i] == pytest.approx(20 * np.log2(odds[j] / odds[i]), abs=1.01)      # +20 points doubles the odds


def test_gbm_respects_monotone_constraints(data):
    m = GBM().fit(data, data["y12"].astype(int))
    x = data.sample(50, random_state=0)
    p = np.column_stack([m.predict(x.assign(smr_naics4=v)) for v in np.linspace(0.4, 2.0, 12)])
    assert (np.diff(p, axis=1) >= -1e-12).all()


def test_unseen_category_is_handled(data):
    m = Scorecard().fit(data, data["y12"].astype(int))
    assert np.isfinite(m.predict(data.head(3).assign(sector="ZZ"))).all()
