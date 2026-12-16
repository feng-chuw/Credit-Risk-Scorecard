"""Check the offline dashboard contract with two independent synthetic runs."""

import json
from bisect import bisect_left
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scorecard import CreditScorecard, ScoreScale
from scorecard.dashboard import main, simulator_rules
from scorecard.data import TARGET, prepare
from scorecard.demo import make_demo
from scorecard.experiment import Experiment
from scripts.standalone import bundle


@pytest.fixture(scope="module")
def simulator():
    data = make_demo(1500, seed=9)
    scale = ScoreScale(base_score=520, good_bad_odds=12, pdo=30)
    return CreditScorecard(scale=scale).fit(data, data[TARGET])


def test_exported_points_match_python_at_cuts_and_missing_values(simulator):
    rules = simulator_rules(simulator, "benchmark")
    assert rules["source"] == "benchmark"
    assert rules["scale"] == {"base_score": 520, "good_bad_odds": 12, "pdo": 30}
    assert list(rules["features"]) == list(simulator.coefficients)
    sample = make_demo(60).drop(columns=TARGET).astype(float)
    sample.loc[0] = np.nan
    for name, spec in rules["features"].items():
        assert set(spec) == {"cuts", "points"}
        assert len(spec["points"]) == len(spec["cuts"]) + 2
        for i, cut in enumerate(spec["cuts"]):
            sample.loc[2 * i + 1, name] = cut
            sample.loc[2 * i + 2, name] = np.nextafter(cut, np.inf)
    clean = prepare(sample)
    points = pd.DataFrame({"base_points": rules["base"]}, index=sample.index)
    for name, spec in rules["features"].items():
        points[name] = [
            spec["points"][-1 if np.isnan(value) else bisect_left(spec["cuts"], value)]
            for value in clean[name]
        ]
    pd.testing.assert_frame_equal(points, simulator.explain(sample))
    np.testing.assert_allclose(points.sum(axis=1), simulator.score(sample).score)


def test_payload_separates_simulation_from_aggregate_metrics(tmp_path, simulator):
    reports, model = tmp_path / "reports", tmp_path / "simulator"
    metrics = Experiment(folds=2).run(make_demo(1200), reports)
    model.mkdir()
    simulator.save(model / "model.json")
    output = tmp_path / "site" / "data.js"
    main(
        [
            "--reports",
            str(reports),
            "--simulator",
            str(model),
            "--source",
            "synthetic",
            "--output",
            str(output),
        ]
    )
    script = output.read_text(encoding="utf-8")
    assert script.startswith("window.SCORECARD = ") and script.endswith(";\n")
    payload = json.loads(script.removeprefix("window.SCORECARD = ").removesuffix(";\n"))
    assert set(payload) == {"metrics", "bands", "folds", "psi", "features", "simulator"}
    assert "base_points" not in payload["metrics"]
    assert payload["metrics"]["holdout"] == metrics["holdout"]
    assert all(metrics[key] == value for key, value in payload["metrics"].items())
    assert payload["simulator"] == simulator_rules(simulator, "synthetic")
    assert sum(b["accounts"] for b in payload["bands"]) == metrics["holdout_rows"]
    assert sum(f["accounts"] for f in payload["folds"]) == metrics["train_rows"]
    assert sum(p["psi"] for p in payload["psi"]) == pytest.approx(metrics["score_psi"])
    assert all(set(v) == {"feature", "iv", "decision"} for v in payload["features"])


def test_source_must_be_explicit():
    with pytest.raises(SystemExit):
        main(["--reports", "train", "--simulator", "demo", "--output", "data.js"])


def test_standalone_dashboard_includes_all_assets_and_only_the_requested_snapshot(tmp_path):
    docs = Path(__file__).resolve().parents[1] / "docs"
    public = bundle(docs / "snapshot.js")
    assert '<script src=' not in public and 'rel="stylesheet"' not in public
    assert public.count("<script>") == public.count("</script>") == 3
    for name in ["snapshot.js", "scoring.js", "dashboard.js", "dashboard.css"]:
        assert (docs / name).read_text(encoding="utf-8") in public
    other = tmp_path / "alternative.js"
    other.write_text('window.SCORECARD = {"note": "</script>"};', encoding="utf-8")
    private = bundle(other)
    assert private.count("</script>") == 3
    assert '"source": "synthetic"' not in private
    assert r"<\/script>" in private
