"""Contracts for the entirely synthetic example data."""

import pandas as pd
import pytest

from scorecard.data import FEATURES, TARGET
from scorecard.demo import make_demo


def test_demo_is_reproducible_and_uses_the_scoring_schema():
    frame = make_demo()
    pd.testing.assert_frame_equal(frame, make_demo(6000, seed=42))
    assert not frame.equals(make_demo(seed=43))
    assert frame.shape == (6000, 11)
    assert tuple(frame.columns) == (*FEATURES, TARGET)
    assert set(frame[TARGET]) == {0, 1}
    missing = frame.columns[frame.isna().any()]
    assert set(missing) == {"MonthlyIncome", "NumberOfDependents"}
    assert (frame.dropna() >= 0).all().all()
    for name in FEATURES:
        if name.startswith("Number"):
            assert (frame[name].dropna() % 1 == 0).all()


def test_demo_has_both_outcomes_for_small_samples():
    assert set(make_demo(2)[TARGET]) == {0, 1}


@pytest.mark.parametrize("rows", [0, 1, 2.5])
def test_demo_rejects_invalid_sample_sizes(rows):
    with pytest.raises(ValueError, match="n_rows"):
        make_demo(rows)
