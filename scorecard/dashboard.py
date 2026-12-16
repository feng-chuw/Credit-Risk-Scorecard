"""Export aggregate diagnostics and a point lookup table for an offline dashboard.

Use a model fitted on synthetic profiles for the public simulator. A benchmark
export reveals the trained model's scoring rules and should remain private.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .model import CreditScorecard

# Only publish statistics used by the interface. The full experiment report
# also stores the benchmark intercept in score points.
DISPLAY_METRICS = (
    "train_rows", "holdout_rows", "holdout", "constant_risk_holdout",
    "cv_auc_mean", "cv_auc_std", "score_psi",
)


def simulator_rules(card, source):
    """Export right-closed intervals followed by one missing-value slot."""
    if source not in ("synthetic", "benchmark"):
        raise ValueError("The simulator source must be synthetic or benchmark.")
    table = card.points_table()
    return {
        "source": source,
        "base": card.scale.points(card.intercept),
        "scale": asdict(card.scale),
        "features": {
            name: {
                "cuts": card.bins[name].cuts,
                "points": table.loc[table.feature == name, "points"].tolist(),
            }
            for name in card.coefficients
        },
    }


def build_payload(reports, simulator, source):
    """Keep the evaluation sample separate from the interactive scoring model."""
    reports = Path(reports)
    metrics = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))

    def records(filename, columns):
        return pd.read_csv(reports / filename, usecols=columns).to_dict(orient="records")

    return {
        "metrics": {key: metrics[key] for key in DISPLAY_METRICS},
        "bands": records(
            "risk_bands.csv",
            ["band", "accounts", "events", "mean_pd", "event_rate", "lift", "cumulative_capture"],
        ),
        "folds": records(
            "cross_validation.csv", ["fold", "accounts", "features", *metrics["holdout"]]
        ),
        "psi": records(
            "score_psi.csv",
            ["bin", "reference_count", "reference_share", "current_count", "current_share", "psi"],
        ),
        "features": records("features.csv", ["feature", "iv", "decision"]),
        "simulator": simulator_rules(CreditScorecard.load(Path(simulator) / "model.json"), source),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", required=True, type=Path, help="Experiment results directory")
    parser.add_argument("--simulator", required=True, type=Path, help="Directory with model.json")
    parser.add_argument(
        "--source", required=True, choices=["synthetic", "benchmark"], help="Simulator provenance"
    )
    parser.add_argument("--output", required=True, type=Path, help="Destination JavaScript file")
    args = parser.parse_args(argv)
    if args.output.suffix != ".js":
        parser.error("The output path must end in .js")
    try:
        payload = build_payload(args.reports, args.simulator, args.source)
        text = json.dumps(payload, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f"window.SCORECARD = {text};\n", encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
