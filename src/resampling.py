"""Class rebalancing scenarios for the SECOM reproduction (arXiv:2406.04533).

Resampling is fitted on the data passed in, so call it on training data only
(inside CV: on each fold's training part). Never resample validation or test data.
"""
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

import config

SCENARIOS = ("I", "II", "III")


def _counts(y):
    counts = pd.Series(y).value_counts().sort_index()
    return ", ".join(f"{label}: {n}" for label, n in counts.items())


def resample(X, y, scenario, seed=config.SEED, verbose=True):
    """Return (X, y) rebalanced according to the scenario.

    "I"    no resampling
    "II"   SMOTE until fail/pass = config.SMOTE_RATIO_II
    "III"  SMOTE until fail/pass = config.SMOTE_RATIO_III, then randomly drop
           pass wafers until fail/pass = config.UNDER_RATIO_III

    X stays a DataFrame with its column names; y is returned as a Series.
    Synthetic rows get a new 0..n-1 index, so the original row index is not kept.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}, choose from {SCENARIOS}")
    y = pd.Series(y, index=X.index, name=getattr(y, "name", None))
    before = _counts(y)

    if scenario == "I":
        X_res, y_res = X, y
    elif scenario == "II":
        X_res, y_res = SMOTE(sampling_strategy=config.SMOTE_RATIO_II, random_state=seed).fit_resample(X, y)
    else:
        X_res, y_res = SMOTE(sampling_strategy=config.SMOTE_RATIO_III, random_state=seed).fit_resample(X, y)
        X_res, y_res = RandomUnderSampler(sampling_strategy=config.UNDER_RATIO_III,
                                          random_state=seed).fit_resample(X_res, y_res)

    if verbose:
        print(f"scenario {scenario:<3} before [{before}]  ->  after [{_counts(y_res)}]")
    return X_res, y_res
