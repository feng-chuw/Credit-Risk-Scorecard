"""Leakage-aware model development and aggregate report generation."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .data import TARGET, prepare, targets
from .evaluation import ScorecardEvaluator
from .model import CreditScorecard
from .plotting import save_diagnostics


def feature_groups(x):
    """Keep identical cleaned profiles on one side of any split."""
    return pd.util.hash_pandas_object(x, index=False).to_numpy()


@dataclass(frozen=True)
class Experiment:
    seed: int = 42
    holdout_fraction: float = 0.2
    folds: int = 5

    def split(self, groups):
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=self.holdout_fraction, random_state=self.seed
        )
        return next(splitter.split(groups, groups=groups))

    def cross_validate(self, x, y, groups):
        """Relearn bins, IV selection, correlation screen and coefficients per fold."""
        rows = []
        for i, (fit, valid) in enumerate(GroupKFold(self.folds).split(x, groups=groups), 1):
            model = CreditScorecard().fit(x.iloc[fit], y[fit])
            pd_valid = model.predict_proba(x.iloc[valid])
            rows.append(
                {
                    "fold": i,
                    "accounts": len(valid),
                    "features": len(model.coefficients),
                    **ScorecardEvaluator.metrics(y[valid], pd_valid),
                }
            )
        return pd.DataFrame(rows)

    def run(self, data, output):
        """Fit one development model. The holdout is reserved for final evaluation."""
        if TARGET not in data:
            raise ValueError(f"Training requires a {TARGET} column.")
        x = prepare(data)
        y = targets(data[TARGET], len(x))
        groups = feature_groups(x)
        train, holdout = self.split(groups)
        dev, val = x.iloc[train], x.iloc[holdout]
        cv = self.cross_validate(dev, y[train], groups[train])
        card = CreditScorecard().fit(dev, y[train])
        reference, current = card.score(dev), card.score(val)
        metrics = ScorecardEvaluator.metrics
        bands = ScorecardEvaluator.risk_bands(y[holdout], current.pd_2y)
        psi, distribution = ScorecardEvaluator.stability(reference.score, current.score)
        profile = dev.describe(percentiles=[0.05, 0.5, 0.95]).T
        profile["missing_fraction"] = dev.isna().mean()
        profile["unique_values"] = dev.nunique()
        baseline = np.full(len(val), y[train].mean())
        report = {
            "seed": self.seed,
            "train_rows": len(train),
            "holdout_rows": len(holdout),
            "event_count": int(y.sum()),
            "duplicate_profiles_beyond_first": len(x) - len(np.unique(groups)),
            "selected_features": list(card.coefficients),
            "base_points": card.scale.points(card.intercept),
            "train": metrics(y[train], reference.pd_2y),
            "holdout": metrics(y[holdout], current.pd_2y),
            "constant_risk_holdout": metrics(y[holdout], baseline),
            "cv_auc_mean": float(cv.roc_auc.mean()),
            "cv_auc_std": float(cv.roc_auc.std()),
            "top_band_share": float(bands.accounts.iloc[0] / len(val)),
            "top_band_capture": float(bands.cumulative_capture.iloc[0]),
            "score_psi": psi,
        }
        out = Path(output)
        out.mkdir(parents=True, exist_ok=True)
        card.save(out / "model.json")
        (out / "metrics.json").write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        tables = {
            "profile": profile.rename_axis("feature").reset_index(),
            "features": card.feature_report(),
            "points": card.points_table(),
            "risk_bands": bands,
            "cross_validation": cv,
            "score_psi": distribution,
        }
        for name, frame in tables.items():
            frame.to_csv(out / f"{name}.csv", index=False, float_format="%.12g")
        save_diagnostics(y[holdout], current.pd_2y, out / "diagnostics.png")
        return report
