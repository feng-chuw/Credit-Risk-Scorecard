"""A transparent scorecard with additive points and portable JSON state."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from .binning import EvidenceBins
from .data import FEATURES, prepare, targets


@dataclass(frozen=True)
class ScoreScale:
    """Anchor 600 points at non-event:event odds of 20:1."""

    base_score: float = 600
    good_bad_odds: float = 20
    pdo: float = 20

    def __post_init__(self):
        if (
            not all(map(math.isfinite, asdict(self).values()))
            or min(self.good_bad_odds, self.pdo) <= 0
        ):
            raise ValueError("Scale must be finite, with positive odds and PDO.")

    @property
    def factor(self):
        return self.pdo / math.log(2)

    def points(self, logit):
        return self.base_score - self.factor * (math.log(self.good_bad_odds) + logit)

    def probability(self, score):
        return expit((self.base_score - score) / self.factor - math.log(self.good_bad_odds))


class CreditScorecard:
    """Fit on raw training features and a binary target. Higher points mean lower risk."""

    def __init__(self, *, min_iv=0.02, max_corr=0.75, scale=None):
        if not (0 <= min_iv < math.inf and 0 < max_corr <= 1):
            raise ValueError("Use min_iv >= 0 and max_corr in (0, 1].")
        self.min_iv = min_iv
        self.max_corr = max_corr
        self.scale = scale or ScoreScale()
        self.coefficients = {}

    def fit(self, frame, y):
        x = prepare(frame)
        if isinstance(y, pd.Series) and not frame.index.equals(y.index):
            raise ValueError("Predictors and target have different row indices.")
        y = targets(y, len(x))
        bins = {k: EvidenceBins.fit(k, x[k], y) for k in FEATURES}
        encoded = pd.DataFrame({k: b.transform(x[k]) for k, b in bins.items()})
        corr = encoded.corr().abs()
        selected, decisions = [], {}
        for k in sorted(FEATURES, key=lambda key: -bins[key].iv):
            if bins[k].iv < self.min_iv or not bins[k].iv:
                decisions[k] = "Low IV"
                continue
            redundant = next(
                (other for other in selected if corr.at[k, other] > self.max_corr), None
            )
            if redundant:
                decisions[k] = f"Correlated with {redundant}"
            else:
                selected.append(k)
                decisions[k] = "Selected"
        if not selected:
            raise ValueError("No predictive features passed the IV screen.")
        lr = LogisticRegression(C=1.0, max_iter=1000, tol=1e-8)
        lr.fit(encoded[selected], y)
        self.bins = bins
        self.decisions = decisions
        self.intercept = float(lr.intercept_[0])
        self.coefficients = dict(zip(selected, lr.coef_[0].tolist()))
        return self

    def _check(self):
        if not self.coefficients:
            raise RuntimeError("Fit or load a scorecard before scoring.")

    def _terms(self, frame):
        self._check()
        x = prepare(frame)
        return pd.DataFrame(
            {k: coef * self.bins[k].transform(x[k]) for k, coef in self.coefficients.items()},
            index=frame.index,
        )

    def predict_proba(self, frame):
        """Return a one-dimensional array of probabilities for class 1."""
        return self.score(frame)["pd_2y"].to_numpy()

    def explain(self, frame):
        """Point contributions, including the intercept, in input row order."""
        points = -self.scale.factor * self._terms(frame)
        points.insert(0, "base_points", self.scale.points(self.intercept))
        return points

    def score(self, frame):
        terms = self._terms(frame)
        logit = self.intercept + terms.to_numpy().sum(axis=1)
        return pd.DataFrame(
            {"pd_2y": expit(logit), "score": self.scale.points(logit)}, index=frame.index
        )

    def feature_report(self):
        self._check()
        return pd.DataFrame(
            [
                {
                    "feature": name,
                    "iv": self.bins[name].iv,
                    "decision": decision,
                    "coefficient": self.coefficients.get(name, np.nan),
                }
                for name, decision in self.decisions.items()
            ]
        )

    def points_table(self):
        self._check()
        tables = []
        for name, coef in self.coefficients.items():
            table = self.bins[name].table()
            table.insert(0, "feature", name)
            table["points"] = -self.scale.factor * coef * table.woe
            tables.append(table)
        return pd.concat(tables, ignore_index=True)

    def save(self, path):
        self._check()
        state = {
            "version": 1,
            "scale": asdict(self.scale),
            "min_iv": self.min_iv,
            "max_corr": self.max_corr,
            "intercept": self.intercept,
            "coefficients": self.coefficients,
            "decisions": self.decisions,
            "bins": {k: asdict(b) for k, b in self.bins.items()},
        }
        Path(path).write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        if state.get("version") != 1:
            raise ValueError("Unsupported scorecard version.")
        model = cls(
            min_iv=state["min_iv"], max_corr=state["max_corr"], scale=ScoreScale(**state["scale"])
        )
        model.intercept = state["intercept"]
        model.coefficients = state["coefficients"]
        model.decisions = state["decisions"]
        model.bins = {k: EvidenceBins(**v) for k, v in state["bins"].items()}
        if (
            set(model.bins) != set(FEATURES)
            or not model.coefficients
            or not set(model.coefficients).issubset(model.bins)
            or not np.isfinite([model.intercept, *model.coefficients.values()]).all()
        ):
            raise ValueError("Invalid model parameters.")
        for b in model.bins.values():
            if (
                len(b.weights) != len(b.cuts) + 2
                or not np.isfinite(b.weights + b.cuts).all()
                or not (np.diff(b.cuts) > 0).all()
            ):
                raise ValueError("Invalid bin specification.")
        return model
