"""Adjacent-bin pooling and supervised weight-of-evidence encoding."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import FEATURES, PAST_DUE


def _prebins(name, observed):
    if name in PAST_DUE:
        cuts = [0, 1, 3, 5]
    elif name == FEATURES[5]:
        cuts = [1, 2, 3, 5, 10, 15]
    elif name in (FEATURES[7], FEATURES[9]):
        cuts = [0, 1, 2, 3, 5]
    else:
        cuts = np.unique(np.quantile(observed, np.arange(1, 21) / 20))
    lo, hi = observed.min(), observed.max()
    return [float(c) for c in cuts if lo <= c < hi]


def _distance(n, bad):
    """Pearson chi-square for each neighboring pair in a 2-by-2 table."""
    rate = bad / n
    pooled = (bad[1:] + bad[:-1]) / (n[1:] + n[:-1])
    variance = pooled * (1 - pooled) * (1 / n[1:] + 1 / n[:-1])
    return np.divide(np.diff(rate) ** 2, variance, out=np.zeros_like(variance), where=variance > 0)


def _merge(cuts, counts, events, direction, minimum, max_bins):
    # Pool sparse intervals first. Then enforce any domain direction and cap size.
    while cuts:
        n = np.asarray(counts)
        bad = np.asarray(events)
        distance = _distance(n, bad)
        if n.min() < minimum:
            smallest = n.argmin()
            candidates = np.arange(max(0, smallest - 1), min(smallest + 1, len(cuts)))
        elif direction and (np.diff(bad / n) * direction < 0).any():
            candidates = np.flatnonzero(np.diff(bad / n) * direction < 0)
        elif len(n) > max_bins:
            candidates = np.arange(len(cuts))
        else:
            break
        j = candidates[distance[candidates].argmin()]
        cuts.pop(j)
        counts[j] += counts.pop(j + 1)
        events[j] += events.pop(j + 1)


@dataclass
class EvidenceBins:
    """Finite right-closed cuts with one additional slot for missing values."""

    cuts: list
    counts: list
    events: list
    weights: list
    iv: float

    @classmethod
    def fit(cls, name, values, y, *, min_share=0.02, max_bins=6):
        values = np.asarray(values, dtype=float)
        valid = ~np.isnan(values)
        observed = values[valid]
        if not observed.size:
            return cls([], [0, len(y)], [0, int(y.sum())], [0.0, 0.0], 0.0)
        raw = _prebins(name, observed)
        ids = np.searchsorted(raw, observed, side="left")
        n = np.bincount(ids, minlength=len(raw) + 1)
        bad = np.bincount(ids, weights=y[valid], minlength=len(n)).astype(int)
        # Interpolated quantiles can create empty intervals on discrete inputs.
        cuts = [c for c, size in zip(raw, n) if size]
        counts, events = n[n > 0].tolist(), bad[n > 0].tolist()
        direction = 1 if name in (FEATURES[0], *PAST_DUE) else -1 if name == "age" else 0
        _merge(cuts, counts, events, direction, min_share * observed.size, max_bins)
        counts.append(int((~valid).sum()))
        events.append(int(y[~valid].sum()))

        bad = np.asarray(events)
        good = np.asarray(counts) - bad
        prior = 0.5 * (np.asarray(counts) > 0)
        p = (bad + prior) / (bad + prior).sum()
        q = (good + prior) / (good + prior).sum()
        woe = np.log(np.divide(p, q, out=np.ones_like(p), where=q > 0))
        return cls(cuts, counts, events, woe.tolist(), float((p - q) @ woe))

    def indices(self, values):
        values = np.asarray(values, dtype=float)
        return np.where(
            np.isnan(values), len(self.cuts) + 1, np.searchsorted(self.cuts, values, side="left")
        )

    def transform(self, values):
        return np.asarray(self.weights)[self.indices(values)]

    def table(self):
        edges = [-np.inf, *self.cuts, np.inf]
        labels = [f"({a}, {b}]" for a, b in zip(edges, edges[1:])]
        frame = pd.DataFrame(
            {
                "interval": labels + ["Missing"],
                "accounts": self.counts,
                "events": self.events,
                "woe": self.weights,
            }
        )
        frame["event_rate"] = frame.events / frame.accounts.replace(0, np.nan)
        return frame
