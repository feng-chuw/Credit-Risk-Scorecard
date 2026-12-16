"""Diagnostics for binary credit outcomes, risk ranking, and score drift."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)


def _vector(values, name):
    """Accept one finite number per observation, in positional order."""
    try:
        result = np.asarray(values, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc
    if result.ndim != 1 or not result.size or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty, finite 1D array.")
    return result


def _outcomes(y_true, probabilities):
    y = _vector(y_true, "y_true")
    p = _vector(probabilities, "probabilities")
    if y.size != p.size:
        raise ValueError("Outcomes and probabilities must have the same length.")
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Outcomes must include both 0 and 1 and no other values.")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")
    return y.astype(int), p


def _cuts(values, count):
    """Right-closed empirical quantiles, with no empty reference buckets."""
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 2:
        raise ValueError("The requested number of buckets must be an integer >= 2.")
    ordered = np.sort(values)
    k = min(count, len(ordered))
    # The rank for quantile j/k is ceil(j * n / k), counted from one.
    ranks = (np.arange(1, k, dtype=np.int64) * len(ordered) - 1) // k
    cuts = np.unique(ordered[ranks])
    cuts = cuts[cuts < ordered[-1]]
    if not cuts.size and ordered[0] != ordered[-1]:
        # The maximum occupies every cut. Separate it from the remaining values.
        return ordered[ordered < ordered[-1]][-1:]
    return cuts


class ScorecardEvaluator:
    """Evaluate event probabilities where class 1 denotes serious delinquency."""

    @staticmethod
    def metrics(y_true, probabilities) -> dict[str, float]:
        """Compute discrimination and probability metrics on a labeled split.

        KS is the largest absolute gap between the two empirical CDFs.
        Average precision uses the stepwise recall-weighted definition.
        """
        y, p = _outcomes(y_true, probabilities)
        auc = float(roc_auc_score(y, p))
        fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
        return {
            "roc_auc": auc,
            "gini": 2 * auc - 1,
            "ks": float(np.abs(tpr - fpr).max()),
            "average_precision": float(average_precision_score(y, p)),
            "brier_score": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, p)),
            "event_rate": float(y.mean()),
            "mean_pd": float(p.mean()),
        }

    @staticmethod
    def risk_bands(y_true, probabilities, n_bands=10) -> pd.DataFrame:
        """Rank accounts from highest to lowest predicted risk within this sample.

        Ties at a cut stay together in the higher-risk group. Consequently,
        groups may be unequal in size and fewer than requested. Capture is
        the fraction of all events observed through the given band.
        """
        y, p = _outcomes(y_true, probabilities)
        band = np.searchsorted(_cuts(-p, n_bands), -p, side="left") + 1
        rows = pd.DataFrame({"band": band, "event": y, "pd": p})
        summary = rows.groupby("band", as_index=False).agg(
            accounts=("event", "size"),
            events=("event", "sum"),
            mean_pd=("pd", "mean"),
            event_rate=("event", "mean"),
        )
        summary["lift"] = summary["event_rate"] / y.mean()
        summary["cumulative_capture"] = summary["events"].cumsum() / y.sum()
        return summary

    @staticmethod
    def stability(reference, current, n_bins=10) -> tuple[float, pd.DataFrame]:
        """Compare score distributions with the population stability index.

        Only the reference sample determines the quantile boundaries. For a
        constant reference the two bins are matches and departures. Shares
        are floored at 1e-6 and renormalized before taking logarithms.
        """
        ref = _vector(reference, "reference")
        cur = _vector(current, "current")
        cuts = _cuts(ref, n_bins)
        if cuts.size:
            edges = [-np.inf, *cuts, np.inf]
            labels = [f"({lo}, {hi}]" for lo, hi in zip(edges, edges[1:])]
            ref_bins = np.searchsorted(cuts, ref, side="left")
            cur_bins = np.searchsorted(cuts, cur, side="left")
        else:
            labels = [f"= {ref[0]}", f"!= {ref[0]}"]
            ref_bins = np.zeros(len(ref), dtype=int)
            cur_bins = (cur != ref[0]).astype(int)

        table = pd.DataFrame({"bin": labels})
        for name, ids in (("reference", ref_bins), ("current", cur_bins)):
            counts = np.bincount(ids, minlength=len(labels))
            shares = np.maximum(counts / counts.sum(), 1e-6)
            table[f"{name}_count"] = counts
            table[f"{name}_share"] = shares / shares.sum()
        expected, actual = table["reference_share"], table["current_share"]
        table["psi"] = (actual - expected) * np.log(actual / expected)
        return float(table["psi"].sum()), table
