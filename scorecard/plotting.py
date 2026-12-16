"""Headless, aggregate-only diagnostics for a binary credit scorecard."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_curve

from .evaluation import ScorecardEvaluator


_INK = "#142F45"
_MUTED = "#485F71"
_RULE = "#DAE4EA"


def _panel(fig, left, title, detail, color, xlabel, ylabel, limit=1.0):
    """Draw a square plotting area with the same scale on both axes."""
    fig.text(left - 0.057, 0.755, title, fontsize=15, weight="bold", color=_INK)
    fig.text(left - 0.057, 0.692, detail, fontsize=11.5, color=color, weight="bold")
    ax = fig.add_axes([left, 0.205, 0.212, 0.425], facecolor="white")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=_RULE, linewidth=0.7)
    ax.tick_params(colors=_MUTED, length=0, pad=5, labelsize=10.5)
    for name, spine in ax.spines.items():
        spine.set_visible(name in ("bottom", "left"))
        spine.set_color(_RULE)
    for axis, label in ((ax.xaxis, xlabel), (ax.yaxis, ylabel)):
        axis.set_ticks(np.linspace(0, limit, 5))
        axis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.labelpad = 7
        axis.set_label_text(label, fontsize=11.5, color=_INK)
    ax.plot([0, limit], [0, limit], color="#8B9CAA", lw=1.3, ls=(0, (4, 3)))
    return ax


def save_diagnostics(y_true, probabilities, destination):
    """Write a PNG to a path or binary stream using unrounded event probabilities.

    The gains curve evaluates every distinct threshold. Its marker shows the
    actual size of the highest-risk band, which may exceed 10% due to ties.
    Calibration uses the same bands as the exported risk table.
    """
    stats = ScorecardEvaluator.metrics(y_true, probabilities)
    bands = ScorecardEvaluator.risk_bands(y_true, probabilities)
    top = bands.iloc[0]
    share = top["accounts"] / len(y_true)
    fpr, tpr, _ = roc_curve(y_true, probabilities, drop_intermediate=False)
    ks_at = np.argmax(np.abs(tpr - fpr))
    # Each threshold admits both true and false positives into the reviewed set.
    rate = stats["event_rate"]
    reviewed = rate * tpr + (1 - rate) * fpr

    fig = Figure(figsize=(12, 6), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.029, 0.897, "Scorecard diagnostics", fontsize=21, weight="bold", color=_INK)
    fig.text(
        0.97,
        0.901,
        f"{len(y_true):,} observations   /   {rate:.2%} event rate",
        fontsize=12,
        color=_MUTED,
        ha="right",
    )
    for height in (0.85, 0.082):
        fig.add_artist(Line2D([0.03, 0.97], [height, height], color=_RULE, lw=1))

    blue, teal, rust = "#215C9D", "#007369", "#B44922"
    roc = _panel(
        fig,
        0.088,
        "ROC curve",
        f"AUC {stats['roc_auc']:.3f}    KS {stats['ks']:.3f}",
        blue,
        "False positive rate",
        "True positive rate",
    )
    roc.plot(fpr, tpr, lw=2.3, color=blue)
    roc.vlines(fpr[ks_at], fpr[ks_at], tpr[ks_at], lw=2, color=blue, alpha=0.55)
    roc.scatter(fpr[ks_at], tpr[ks_at], s=64, color=blue, edgecolor="white", zorder=3)

    capture = top["cumulative_capture"]
    gains = _panel(
        fig,
        0.419,
        "Cumulative gains",
        f"Top {share:.1%} capture {capture:.1%} of events",
        teal,
        "Share ranked by risk",
        "Events captured",
    )
    gains.plot(reviewed, tpr, lw=2.3, color=teal)
    gains.vlines(share, 0, capture, lw=1.5, color=teal, alpha=0.55)
    gains.scatter(share, capture, s=64, color=teal, edgecolor="white", zorder=3)

    peak = bands[["mean_pd", "event_rate"]].max().max()
    # Use whole percentage point intervals while fitting all observed rates.
    limit = min(1.0, 0.04 * np.ceil(1.07 * peak / 0.04))
    calibration = _panel(
        fig,
        0.75,
        "Calibration",
        f"Brier score {stats['brier_score']:.4f}",
        rust,
        "Mean predicted risk",
        "Observed event rate",
        limit,
    )
    calibration.scatter(
        bands["mean_pd"],
        bands["event_rate"],
        s=57,
        facecolor=rust,
        edgecolor="white",
        linewidth=1,
        zorder=3,
        clip_on=False,
    )
    fig.text(
        0.03,
        0.029,
        "Dashed lines show random ranking (left and center) and perfect "
        "calibration (right). Each orange point represents one risk band.",
        fontsize=10.5,
        color=_MUTED,
    )
    fig.savefig(destination, format="png", dpi=180)
