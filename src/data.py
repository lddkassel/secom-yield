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
    """Split by test time: the earliest wafers train, the latest wafers test.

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


def load_split(verbose: bool = False, seed=None):
    """Load SECOM and split it 70/30 (config.SPLIT_METHOD: "time" or "stratified"),
    as every script and test does.

    What happens on all wafers before the split depends on config.PREPROCESS_MODE
    (no labels are used in any of it):
      "before_split"       GlobalPreprocessor: drop missing -> impute -> drop constant -> correlation
      "drop_before_split"  DropMissingConstant: drop high-missing and constant columns
      "fold"               nothing
    seed: random_state of the stratified split (default config.SEED); unused for "time".
    Returns X_train, X_test, y_train, y_test, ts_train, ts_test.
    """
    import config
    from preprocess import DropMissingConstant, GlobalPreprocessor

    X, y, timestamp = load_secom()
    if config.PREPROCESS_MODE == "before_split":
        step = GlobalPreprocessor().fit(X)
    elif config.PREPROCESS_MODE == "drop_before_split":
        step = DropMissingConstant().fit(X)
    elif config.PREPROCESS_MODE == "fold":
        step = None
    else:
        raise ValueError(f"unknown config.PREPROCESS_MODE {config.PREPROCESS_MODE!r}")
    if step is not None:
        X = step.transform(X)
        if verbose:
            print(step.report() + "  (all data, before the split)")
    if config.SPLIT_METHOD == "time":
        return time_split(X, y, timestamp, test_size=config.TEST_SIZE)
    if config.SPLIT_METHOD == "stratified":
        return stratified_split(X, y, timestamp, test_size=config.TEST_SIZE,
                                random_state=config.SEED if seed is None else seed)
    raise ValueError(f"unknown config.SPLIT_METHOD {config.SPLIT_METHOD!r}")


def stratified_split(X, y, timestamp, test_size: float, random_state: int):
    """Random split that keeps the fail share the same in train and test.

    Returns X_train, X_test, y_train, y_test, ts_train, ts_test (each sorted by time),
    in the same order as sklearn's train_test_split.
    """
    from sklearn.model_selection import train_test_split

    if not (X.index.equals(y.index) and X.index.equals(timestamp.index)):
        raise ValueError("X, y and timestamp must share the same index")
    idx_train, idx_test = train_test_split(X.index, test_size=test_size, stratify=y,
                                           random_state=random_state)
    idx_train = timestamp.loc[idx_train].sort_values(kind="stable").index
    idx_test = timestamp.loc[idx_test].sort_values(kind="stable").index
    return (X.loc[idx_train], X.loc[idx_test], y.loc[idx_train], y.loc[idx_test],
            timestamp.loc[idx_train], timestamp.loc[idx_test])
