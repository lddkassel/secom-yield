"""Load the raw UCI SECOM files into pandas.

secom.data         1567 rows x 590 space-separated sensor values, "NaN" = missing
secom_labels.data  1567 rows: label (-1 = pass, 1 = fail) and a quoted timestamp
"""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "secom"


def load_secom(raw_dir: Path = RAW_DIR, sort_by_time: bool = True):
    """Return (X, y, timestamp).

    X          DataFrame of 590 float features named f000 ... f589
    y          Series, 1 = fail, 0 = pass
    timestamp  Series of datetimes (test time of each wafer)

    All three share the same index (the original row number), so rows stay
    aligned after sorting or splitting.
    """
    raw_dir = Path(raw_dir)

    X = pd.read_csv(raw_dir / "secom.data", sep=r"\s+", header=None, na_values="NaN")
    X.columns = [f"f{i:03d}" for i in range(X.shape[1])]

    labels = pd.read_csv(
        raw_dir / "secom_labels.data",
        sep=" ",
        header=None,
        names=["label", "timestamp"],
        quotechar='"',
    )
    if len(labels) != len(X):
        raise ValueError(f"row mismatch: {len(X)} feature rows vs {len(labels)} labels")

    y = (labels["label"] == 1).astype(int).rename("fail")
    timestamp = pd.to_datetime(labels["timestamp"], format="%d/%m/%Y %H:%M:%S").rename("timestamp")

    if sort_by_time:
        order = timestamp.sort_values(kind="stable").index
        X, y, timestamp = X.loc[order], y.loc[order], timestamp.loc[order]

    return X, y, timestamp


def time_split(X, y, timestamp, test_size: float = 0.3):
    """Used by notebook 03 (exploration only; the paper pipeline uses 5-fold CV).

    Split by test time: the earliest wafers train, the latest wafers test.

    test_size  share of wafers that goes to the test set (0 < test_size < 1)

    The cut is moved later if needed so wafers with the same timestamp never
    end up on both sides. Returns X_train, X_test, y_train, y_test, ts_train, ts_test,
    in the same order as sklearn's train_test_split.
    """
    if not 0 < test_size < 1:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")
    if not (X.index.equals(y.index) and X.index.equals(timestamp.index)):
        raise ValueError("X, y and timestamp must share the same index")

    order = timestamp.sort_values(kind="stable").index
    X, y, timestamp = X.loc[order], y.loc[order], timestamp.loc[order]

    n_train = int(round(len(X) * (1 - test_size)))
    if not 0 < n_train < len(X):
        raise ValueError("test_size leaves an empty train or test set")
    cut_time = timestamp.iloc[n_train]
    is_train = (timestamp < cut_time).to_numpy()
    if is_train.all() or not is_train.any():
        raise ValueError("cannot split: all timestamps around the cut are identical")

    return (X[is_train], X[~is_train], y[is_train], y[~is_train],
            timestamp[is_train], timestamp[~is_train])

