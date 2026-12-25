"""The most important tests of the project: the future must not be visible."""

import numpy as np
import pandas as pd
import pytest

from sanad import features
from sanad.data import warehouse
from sanad.models.pd_model import years_back

T = "2018-06-30"


def test_features_do_not_change_when_the_future_changes(sample_file):
    """Rewrite everything that happens after T, rebuild the snapshot, and require identical features."""
    con = warehouse.connect(file=":memory:")
    warehouse.build(con, sample_file)
    before = features.snapshot(con, T)
    con.execute(f"DELETE FROM loans WHERE approval_date > DATE '{T}'")
    con.execute(f"UPDATE loans SET cause = 0, loss_amount = NULL, exit_date = NULL WHERE exit_date > DATE '{T}'")
    con.execute("UPDATE loans SET term_recorded = 1")
    after = features.snapshot(con, T)
    con.close()
    pd.testing.assert_frame_equal(before[["loan_id", *features.FEATURES]], after[["loan_id", *features.FEATURES]])
    assert before["y12"].sum() > 0 and after["y12"].sum() == 0       # the outcome, on the other hand, did change


def test_forbidden_fields_are_not_features():
    assert not set(features.FORBIDDEN) & set(features.FEATURES)


def test_outcome_missing_when_window_is_not_finished(con):
    assert features.snapshot(con, "2025-12-31")["y12"].isna().all()
    assert features.snapshot(con, "2025-06-30")["y12"].notna().all()


def test_outcome_window_is_twelve_months(con):
    s = features.snapshot(con, T).set_index("loan_id")
    x = con.execute("SELECT loan_id, exit_date, cause FROM loans").df().set_index("loan_id").loc[s.index]
    d = pd.to_datetime(x.exit_date)
    expected = (x.cause == 1) & (d > T) & (d <= "2019-06-30")
    np.testing.assert_array_equal(s["y12"].to_numpy(), expected.to_numpy().astype(int))


@pytest.mark.parametrize("t", ["2019-06-30", "2025-06-30"])
def test_training_outcomes_are_known_before_calibration(t):
    last_train_outcome = pd.Timestamp(years_back(t, 2)) + pd.DateOffset(years=1)
    assert last_train_outcome <= pd.Timestamp(years_back(t, 1)) < pd.Timestamp(t)
