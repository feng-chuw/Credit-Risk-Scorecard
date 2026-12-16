"""Input contract for Give Me Some Credit and compatible synthetic files."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

TARGET = "SeriousDlqin2yrs"
FEATURES = (
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
)
PAST_DUE = (FEATURES[2], FEATURES[6], FEATURES[8])


def read_data(path, *, labeled):
    """Read a CSV or the corresponding CSV inside an archive, without extraction."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        name = "cs-training.csv" if labeled else "cs-test.csv"
        with ZipFile(path) as z:
            matches = [f for f in z.infolist() if Path(f.filename).name == name]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {name} inside the archive.")
            with z.open(matches[0]) as stream:
                data = pd.read_csv(stream)
    else:
        data = pd.read_csv(path)
    if "Unnamed: 0" in data and "Id" not in data:
        data = data.rename(columns={"Unnamed: 0": "Id"})
    return data


def prepare(frame):
    """Select only the ten predictors. No learned statistics or row deletion."""
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise ValueError("Expected a nonempty DataFrame with unique column names.")
    absent = set(FEATURES).difference(frame.columns)
    if absent:
        raise ValueError(f"Missing features: {', '.join(sorted(absent))}")
    x = frame.loc[:, list(FEATURES)].apply(pd.to_numeric, errors="raise").astype(float)
    if np.isinf(x.to_numpy()).any() or (x < 0).any().any():
        raise ValueError("Features must be nonnegative finite numbers or missing.")
    x.loc[x.age == 0, "age"] = np.nan
    for name in PAST_DUE:
        x[name] = x[name].replace([96, 98], np.nan)
    return x


def targets(values, n):
    y = np.asarray(values)
    if y.shape != (n,) or not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError(f"Expected {n} labels including both 0 and 1, with no missing values.")
    return y.astype(int)
