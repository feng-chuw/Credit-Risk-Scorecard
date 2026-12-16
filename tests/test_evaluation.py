"""Small, hand-checkable diagnostics including tied and shifted scores."""

import numpy as np
import pandas as pd
import pytest

from scorecard.evaluation import ScorecardEvaluator


def test_known_ranking_and_losses():
    stats = ScorecardEvaluator.metrics([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert stats == pytest.approx(
        {
            "roc_auc": 0.75,
            "gini": 0.5,
            "ks": 0.5,
            "average_precision": (1 + 2 / 3) / 2,
            "brier_score": (0.01 + 0.16 + 0.65**2 + 0.04) / 4,
            "log_loss": -np.log([0.9, 0.6, 0.35, 0.8]).mean(),
            "event_rate": 0.5,
            "mean_pd": 0.4125,
        }
    )
    assert all(type(value) is float for value in stats.values())


def test_extreme_probabilities_and_constant_predictions():
    inverted = ScorecardEvaluator.metrics([0, 1], [1, 0])
    assert np.isfinite(inverted["log_loss"])
    assert inverted["ks"] == 1
    tied = ScorecardEvaluator.metrics([0, 1], [0.5, 0.5])
    assert tied["ks"] == 0
    assert tied["roc_auc"] == 0.5


def test_band_boundaries_are_tie_safe_and_independent_of_row_order():
    y = np.array([1, 0, 1, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.8, 0.7, 0.4, 0.2])
    bands = ScorecardEvaluator.risk_bands(y, p, 3)
    assert bands["band"].tolist() == [1, 2, 3]
    assert bands["accounts"].tolist() == [3, 1, 2]
    assert bands["events"].tolist() == [2, 1, 0]
    assert bands["mean_pd"].is_monotonic_decreasing
    assert bands["lift"].tolist() == pytest.approx([4 / 3, 2, 0])
    assert bands["cumulative_capture"].tolist() == pytest.approx([2 / 3, 1, 1])
    reverse = ScorecardEvaluator.risk_bands(y[::-1], p[::-1], 3)
    pd.testing.assert_frame_equal(bands, reverse)


def test_constant_probabilities_give_one_band():
    bands = ScorecardEvaluator.risk_bands([1, 0, 0], [0.4] * 3)
    assert bands["accounts"].tolist() == [3]
    assert bands["lift"].tolist() == [1]


def test_psi_uses_reference_only_including_out_of_range_observations():
    psi, table = ScorecardEvaluator.stability([1, 2, 3, 4], [-1, 5, 6, 10], 2)
    assert table["reference_count"].tolist() == [2, 2]
    assert table["current_count"].tolist() == [1, 3]
    assert psi == pytest.approx(0.25 * np.log(3))
    assert psi == pytest.approx(table["psi"].sum())


def test_psi_handles_duplicate_edges_and_empty_bins():
    reference = [10] + [20] * 19
    psi, table = ScorecardEvaluator.stability(reference, [10, 10])
    assert table["reference_count"].tolist() == [1, 19]
    assert table["current_count"].tolist() == [2, 0]
    assert np.isfinite(psi) and psi > 0
    assert table["current_share"].sum() == pytest.approx(1)
    assert ScorecardEvaluator.stability(reference, reference * 3)[0] == 0


def test_constant_reference_detects_departure_on_either_side():
    assert ScorecardEvaluator.stability([500], [500, 500])[0] == 0
    for value in (499, 501):
        psi, table = ScorecardEvaluator.stability([500], [value])
        assert np.isfinite(psi) and psi > 0
        assert table["current_count"].tolist() == [0, 1]


@pytest.mark.parametrize(
    "labels, predictions",
    [
        ([], []),
        ([1, 1], [0.1, 0.2]),
        ([1, 2], [0.1, 0.2]),
        ([0, 1], [0.1]),
        ([0, 1], [[0.1], [0.2]]),
        ([0, 1], [0.5, np.nan]),
        ([0, 1], [0.5, 1.1]),
    ],
)
def test_invalid_labeled_data(labels, predictions):
    for method in (ScorecardEvaluator.metrics, ScorecardEvaluator.risk_bands):
        with pytest.raises(ValueError):
            method(labels, predictions)


@pytest.mark.parametrize("count", [1, 0, -1, 2.1, True])
def test_invalid_bucket_count(count):
    with pytest.raises(ValueError):
        ScorecardEvaluator.risk_bands([0, 1], [0.1, 0.5], count)
    with pytest.raises(ValueError):
        ScorecardEvaluator.stability([500], [510], count)


@pytest.mark.parametrize("bad", [[], [np.inf], [np.nan], ["invalid"], [[3]]])
def test_invalid_score_distributions(bad):
    with pytest.raises(ValueError):
        ScorecardEvaluator.stability(bad, [500])
    with pytest.raises(ValueError):
        ScorecardEvaluator.stability([500], bad)
