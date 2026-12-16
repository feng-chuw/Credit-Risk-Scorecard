"""End-to-end tests with temporary, entirely synthetic files."""

import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from scorecard import CreditScorecard
from scorecard.__main__ import main
from scorecard.data import FEATURES, PAST_DUE, TARGET, prepare, read_data
from scorecard.demo import make_demo
from scorecard.experiment import Experiment, feature_groups


def test_sentinels_and_missing_values_are_preserved_as_separate_bins():
    sample = make_demo(10)
    sample.loc[0, "age"] = 0
    sample.loc[1, list(PAST_DUE)] = [96, 98, 2]
    sample.loc[2, FEATURES[0]] = 5.1
    clean = prepare(sample)
    assert np.isnan(clean.loc[0, "age"])
    assert clean.loc[1, list(PAST_DUE)].isna().tolist() == [True, True, False]
    assert clean.loc[2, FEATURES[0]] == 5.1
    assert sample.loc[0, "age"] == 0


def test_holdout_labels_cannot_influence_training(tmp_path):
    data = make_demo(1200)
    data = pd.concat([data, data.head(80)], ignore_index=True)
    exp = Experiment(seed=27, folds=3)
    groups = feature_groups(prepare(data))
    dev, val = exp.split(groups)
    assert not set(groups[dev]).intersection(groups[val])
    changed = data.copy()
    changed.loc[val, TARGET] = 1 - data.loc[val, TARGET]
    first = exp.run(data, tmp_path / "first")
    second = exp.run(changed, tmp_path / "second")
    assert first["holdout"] != second["holdout"]
    for name in ["model.json", "cross_validation.csv", "features.csv", "profile.csv"]:
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()


def test_zip_train_and_score(tmp_path):
    train = make_demo(1400)
    batch = make_demo(20).drop(columns=TARGET)
    batch.index += 1
    archive = tmp_path / "data.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("materials/cs-training.csv", train.to_csv(index=False))
        z.writestr("materials/cs-test.csv", batch.to_csv())
        z.writestr("unused.py", "raise RuntimeError()")
    out = tmp_path / "model"
    main(["train", "--input", str(archive), "--out", str(out), "--folds", "3"])
    assert (out / "diagnostics.png").read_bytes().startswith(b"\x89PNG")
    summary = json.loads((out / "metrics.json").read_text())
    assert summary["train_rows"] + summary["holdout_rows"] == len(train)
    assert pd.read_csv(out / "risk_bands.csv").accounts.sum() == summary["holdout_rows"]
    model = out / "model.json"
    scores = tmp_path / "predictions.csv"
    args = [
        "score",
        "--input",
        str(archive),
        "--out",
        str(scores),
        "--model",
        str(model),
        "--explain",
    ]
    main(args)
    saved = pd.read_csv(scores)
    assert saved.Id.tolist() == batch.index.tolist()
    assert TARGET not in saved
    np.testing.assert_allclose(saved.filter(regex="^points_").sum(axis=1), saved.score)
    np.testing.assert_allclose(saved.pd_2y, CreditScorecard.load(model).predict_proba(batch))
    with pytest.raises(SystemExit):
        main(args)


def test_bad_archive_and_missing_target(tmp_path):
    source = tmp_path / "bad.zip"
    with ZipFile(source, "w") as z:
        for key in ["a", "b"]:
            z.writestr(f"{key}/cs-training.csv", "foo")
    with pytest.raises(ValueError, match="exactly one"):
        read_data(source, labeled=True)
    with pytest.raises(ValueError, match=TARGET):
        Experiment().run(make_demo().drop(columns=TARGET), tmp_path)
