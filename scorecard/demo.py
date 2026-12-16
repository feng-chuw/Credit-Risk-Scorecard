"""Offline example data. No source records or fitted model parameters are used."""

import numpy as np
import pandas as pd

from .data import FEATURES, TARGET


def make_demo(n_rows: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Generate fictional borrower histories with a binary two-year event.

    All distributions and coefficients are invented to exercise the pipeline.
    Demo performance is not evidence of accuracy on real borrowers.
    """
    if not isinstance(n_rows, (int, np.integer)) or n_rows < 2:
        raise ValueError("n_rows must be an integer of at least 2")

    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(50, 14, n_rows).round(), 21, 90).astype(int)
    income = rng.lognormal(np.log(5000), 0.65, n_rows).round()
    dependents = rng.poisson(0.9, n_rows).astype(float)
    mortgages = rng.poisson(0.8, n_rows)
    open_lines = mortgages + rng.poisson(6, n_rows) + 1

    # Shared financial stress induces correlation between the three late counts.
    stress = rng.beta(1.2, 3.0, n_rows)
    utilization = np.minimum(stress * rng.lognormal(0, 0.4, n_rows), 1.5)
    debt_ratio = (400 + 700 * mortgages + 1600 * stress) / income
    late_30 = rng.poisson(2.5 * stress**2)
    late_60 = rng.poisson(1.7 * stress**3)
    late_90 = rng.poisson(2.0 * stress**3)

    log_odds = (
        -4.5
        + 2.4 * utilization
        + 0.6 * np.minimum(debt_ratio, 2)
        + 0.45 * late_30
        + 0.6 * late_60
        + 0.9 * late_90
    )
    event = rng.binomial(1, 1 / (1 + np.exp(-log_odds)))
    # Keep both outcomes available even in a tiny example.
    if event.min() == event.max():
        index = log_odds.argmax() if event[0] == 0 else log_odds.argmin()
        event[index] = 1 - event[index]

    income[rng.random(n_rows) < 0.18] = np.nan
    dependents[rng.random(n_rows) < 0.03] = np.nan
    columns = (
        utilization,
        age,
        late_30,
        debt_ratio,
        income,
        open_lines,
        late_90,
        mortgages,
        late_60,
        dependents,
    )
    frame = pd.DataFrame(dict(zip(FEATURES, columns)))
    frame[TARGET] = event
    return frame
