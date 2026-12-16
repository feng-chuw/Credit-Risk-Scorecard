"""Headless diagnostics for a binary credit scorecard."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_curve

from .evaluation import ScorecardEvaluator


def save_diagnostics(y_true, probabilities, destination):
    """Plot holdout discrimination, risk capture and calibration."""
    stats = ScorecardEvaluator.metrics(y_true, probabilities)
    bands = ScorecardEvaluator.risk_bands(y_true, probabilities)
    fpr, tpr, _ = roc_curve(y_true, probabilities, drop_intermediate=False)
    reviewed = stats["event_rate"] * tpr + (1 - stats["event_rate"]) * fpr
    fig = Figure(figsize=(11, 3.4), facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    blue = "#305a80"
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#777777")
        ax.tick_params(labelsize=9, colors="#333333", length=3)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].plot(fpr, tpr, color=blue, lw=1.7,
                 label=f"AUC = {stats['roc_auc']:.3f}\nKS = {stats['ks']:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="#999999", lw=0.9)
    axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate",
                xlim=(0, 1), ylim=(0, 1))
    axes[0].legend(loc="lower right", frameon=False, fontsize=9)
    axes[1].plot(reviewed, tpr, color=blue, lw=1.7)
    axes[1].plot([0, 1], [0, 1], "--", color="#999999", lw=0.9)
    axes[1].set(title="Cumulative gains", xlabel="Share of profiles ranked by risk",
                ylabel="Share of events captured", xlim=(0, 1), ylim=(0, 1))
    peak = bands[["mean_pd", "event_rate"]].max().max()
    limit = min(1.0, 0.04 * np.ceil(1.07 * peak / 0.04))
    axes[2].scatter(bands["mean_pd"], bands["event_rate"], s=22, color=blue, zorder=3)
    axes[2].plot([0, limit], [0, limit], "--", color="#999999", lw=0.9)
    axes[2].set(title="Calibration by risk band", xlabel="Mean predicted probability",
                ylabel="Observed event rate", xlim=(0, limit), ylim=(0, limit))
    for ax in axes:
        ax.title.set_fontsize(11)
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)
    fig.savefig(destination, format="png", dpi=180)
