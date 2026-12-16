"""Verify scorecard arithmetic, training boundaries, and portable inference."""

import numpy as np
import pandas as pd
import pytest

from scorecard import CreditScorecard, ScoreScale
from scorecard.binning import EvidenceBins
from scorecard.data import FEATURES, PAST_DUE, TARGET
from scorecard.demo import make_demo


@pytest.fixture(scope="module")
def trained():
    sample = make_demo(2000)
    train = sample.iloc[:1600]
    card = CreditScorecard().fit(train, train[TARGET])
    return card, sample.iloc[1600:]


def test_closed_cuts_and_smoothed_evidence_for_pure_bins():
    values = [0, 0, 1, 1, np.nan, np.nan]
    bins = EvidenceBins.fit(PAST_DUE[0], values, np.array([0, 0, 1, 1, 0, 0]))
    assert bins.cuts == [0]
    assert bins.indices([0, np.nextafter(0.0, 1.0), 99, np.nan]).tolist() == [0, 1, 1, 2]
    # A half-count per observed bin and class keeps pure bins finite.
    events = np.array([0.5, 2.5, 0.5]) / 3.5
    nonevents = np.array([2.5, 0.5, 2.5]) / 5.5
    expected = np.log(events / nonevents)
    np.testing.assert_allclose(bins.transform([0, 1, np.nan]), expected)
    assert bins.iv == pytest.approx((events - nonevents) @ expected)


@pytest.mark.parametrize("value", [np.nan, 10.0])
def test_uninformative_features_have_neutral_evidence(value):
    bins = EvidenceBins.fit("age", [value] * 3, np.array([1, 0, 0]))
    assert bins.iv == 0
    np.testing.assert_array_equal(bins.transform([20, 80, np.nan]), [0.0, 0.0, 0.0])


@pytest.mark.parametrize("name, direction", [(FEATURES[0], 1), ("age", -1), (PAST_DUE[1], 1)])
def test_nonmonotone_event_rates_are_pooled(name, direction):
    values = np.repeat([0, 1, 2, 4, 6], 10)
    if name == "age":
        values = 70 - values
    events = np.concatenate([np.arange(10) < k for k in [1, 7, 4, 8, 9]])
    bins = EvidenceBins.fit(name, values, events)
    observed = bins.table().iloc[:-1]
    assert 1 < len(observed) < 5
    assert observed.accounts.sum() == len(values)
    assert observed.events.sum() == events.sum()
    assert (direction * np.diff(observed.event_rate) >= 0).all()
    assert bins.transform([np.nan])[0] == 0


@pytest.mark.parametrize("scale", [ScoreScale(), ScoreScale(500, 12, 35)])
def test_score_anchor_and_points_to_double_non_event_odds(scale):
    odds = scale.good_bad_odds * np.array([0.5, 1.0, 2.0])
    points = scale.points(-np.log(odds))
    np.testing.assert_allclose(points, scale.base_score + scale.pdo * np.array([-1, 0, 1]))
    np.testing.assert_allclose(scale.probability(points), 1 / (1 + odds))


def test_point_contributions_reconstruct_lower_scores_for_higher_risk(trained):
    card, holdout = trained
    scores = card.score(holdout)
    explanation = card.explain(holdout)
    assert scores.index.equals(holdout.index)
    assert explanation.index.equals(holdout.index)
    assert scores["pd_2y"].nunique() > 1
    assert scores.sort_values("pd_2y")["score"].is_monotonic_decreasing
    np.testing.assert_allclose(explanation.sum(axis=1), scores["score"])
    np.testing.assert_allclose(card.scale.probability(scores["score"]), scores["pd_2y"])
    assert card.predict_proba(holdout).shape == (len(holdout),)


def test_target_id_and_scoring_batch_have_no_effect(trained):
    card, holdout = trained
    expected = card.score(holdout[list(FEATURES)])
    altered = holdout.assign(Id=np.arange(len(holdout)), **{TARGET: 1 - holdout[TARGET]})
    pd.testing.assert_frame_equal(card.score(altered.iloc[::-1, ::-1]), expected.iloc[::-1])
    pd.testing.assert_frame_equal(card.score(altered.iloc[:1]), expected.iloc[:1])
    assert set(card.feature_report().feature) == set(FEATURES)
    assert all(sum(b.counts) == 1600 for b in card.bins.values())


def test_json_round_trip_preserves_scoring_and_audit_tables(trained, tmp_path):
    card, holdout = trained
    path = tmp_path / "card.json"
    card.save(path)
    restored = CreditScorecard.load(path)
    for method in ("score", "explain"):
        pd.testing.assert_frame_equal(
            getattr(restored, method)(holdout), getattr(card, method)(holdout)
        )
    pd.testing.assert_frame_equal(restored.points_table(), card.points_table())
    pd.testing.assert_frame_equal(restored.feature_report(), card.feature_report())


def test_invalid_labels_and_unfitted_inference():
    frame = make_demo(10)
    with pytest.raises(RuntimeError):
        CreditScorecard().score(frame)
    for labels in (frame[TARGET].iloc[::-1], np.zeros(10), np.arange(10), np.ones((10, 1))):
        with pytest.raises(ValueError):
            CreditScorecard().fit(frame, labels)


def test_missing_or_invalid_inputs_are_rejected(trained):
    card, holdout = trained
    for frame in (holdout.drop(columns="age"), holdout.assign(age=-1), holdout.assign(age=np.inf)):
        with pytest.raises(ValueError):
            card.score(frame)


@pytest.mark.parametrize("params", [{"pdo": 0}, {"good_bad_odds": -1}, {"base_score": np.nan}])
def test_invalid_scale(params):
    with pytest.raises(ValueError):
        ScoreScale(**params)
