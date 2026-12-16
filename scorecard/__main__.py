"""Command-line interface for offline training and batch scoring."""

import argparse
from pathlib import Path

from .data import read_data
from .demo import make_demo
from .experiment import Experiment
from .model import CreditScorecard


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m scorecard")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in [
        ("demo", "Run on simulated data"),
        ("train", "Train on a labeled CSV or ZIP"),
    ]:
        cmd = commands.add_parser(name, help=description)
        if name == "train":
            cmd.add_argument("--input", type=Path, required=True)
        cmd.add_argument("--out", type=Path, default=Path("artifacts") / name)
        cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument("--folds", type=int, choices=range(2, 11), default=5)
    score = commands.add_parser("score", help="Score a CSV or the test CSV in a ZIP")
    score.add_argument("--input", type=Path, required=True)
    score.add_argument("--model", type=Path, required=True)
    score.add_argument("--out", type=Path, default=Path("artifacts/scores.csv"))
    score.add_argument("--explain", action="store_true", help="Append additive points")
    args = parser.parse_args(argv)
    try:
        if args.command == "score":
            card = CreditScorecard.load(args.model)
            data = read_data(args.input, labeled=False)
            output = card.score(data)
            if "Id" in data:
                output.insert(0, "Id", data["Id"])
            if args.explain:
                output = output.join(card.explain(data).add_prefix("points_"))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            output.to_csv(args.out, index=False, mode="x")
            print(f"Scored {len(data):,} records. Saved to {args.out}")
            return

        if args.out.exists() and any(args.out.iterdir()):
            parser.error("Use --out with a new or empty directory.")
        data = (
            make_demo(seed=args.seed)
            if args.command == "demo"
            else read_data(args.input, labeled=True)
        )
        report = Experiment(seed=args.seed, folds=args.folds).run(data, args.out)
        m = report["holdout"]
        print(f"{args.command.upper()} | {report['holdout_rows']:,} holdout records")
        print(f"ROC AUC {m['roc_auc']:.4f} | KS {m['ks']:.4f} | Brier {m['brier_score']:.5f}")
        print(f"Model and reports saved to {args.out}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
