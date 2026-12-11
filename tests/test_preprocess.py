"""Checks for src/preprocess.py. Run from the project root:

    secom-venv/bin/python tests/test_preprocess.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config
from data import load_secom, time_split
import numpy as np
from sklearn.pipeline import Pipeline

from preprocess import CorrelationFilter, DropMissingConstant, Imputer


def test_drop_missing_constant():
    X, y, ts = load_secom()
    X_train, X_test, *_ = time_split(X, y, ts, test_size=config.TEST_SIZE)

    step = DropMissingConstant().fit(X_train)      # fit on train only
    Xt_train = step.transform(X_train)
    Xt_test = step.transform(X_test)

    assert Xt_test.shape[0] == X_test.shape[0], "test row count changed"
    assert list(Xt_test.columns) == list(Xt_train.columns), "test columns differ from train"
    assert list(Xt_train.columns) == step.columns_
    assert not set(step.dropped_missing_) & set(step.dropped_constant_)
    assert len(step.columns_) + len(step.dropped_missing_) + len(step.dropped_constant_) == X.shape[1]

    print(f"train {X_train.shape} -> {Xt_train.shape}, test {X_test.shape} -> {Xt_test.shape}")
    print(step.report())
    print("dropped for missing:", step.dropped_missing_)
    return step


def test_imputer():
    X, y, ts = load_secom()
    X_train, X_test, *_ = time_split(X, y, ts, test_size=config.TEST_SIZE)
    drop = DropMissingConstant().fit(X_train)
    X_train, X_test = drop.transform(X_train), drop.transform(X_test)
    print(f"\nimputing {X_train.shape[1]} columns; NaN cells: "
          f"train {int(X_train.isna().sum().sum())}, test {int(X_test.isna().sum().sum())}")

    for method in Imputer.METHODS:
        start = time.perf_counter()
        imp = Imputer(method=method).fit(X_train)          # fit on train only
        fit_s = time.perf_counter() - start
        Xi_train = imp.transform(X_train)
        Xi_test = imp.transform(X_test)

        assert not Xi_test.isna().any().any(), f"{method}: NaN left in test"
        assert not Xi_train.isna().any().any(), f"{method}: NaN left in train"
        assert list(Xi_test.columns) == list(X_test.columns)
        assert Xi_test.index.equals(X_test.index)
        # values that were present must not change
        present = X_test.notna()
        assert (Xi_test[present] == X_test[present]).sum().sum() == present.sum().sum()

        total_s = time.perf_counter() - start
        print(f"{method:>14}: fit on train {fit_s:6.2f} s, fit + transform train/test {total_s:6.2f} s")


def test_correlation_filter_pipeline():
    X, y, ts = load_secom()
    X_train, X_test, *_ = time_split(X, y, ts, test_size=config.TEST_SIZE)

    pipe = Pipeline([
        ("drop", DropMissingConstant()),
        ("impute", Imputer(method="knn")),
        ("corr", CorrelationFilter()),
    ]).fit(X_train)                                     # fit on train only
    Xp_train = pipe.transform(X_train)
    Xp_test = pipe.transform(X_test)

    corr = pipe.named_steps["corr"]
    assert list(Xp_test.columns) == list(Xp_train.columns) == corr.columns_
    assert Xp_test.shape[0] == X_test.shape[0]
    # no pair of kept columns is above the threshold on train
    r = np.abs(np.corrcoef(Xp_train.to_numpy(), rowvar=False))
    np.fill_diagonal(r, 0)
    assert np.nanmax(r) <= config.CORR_THRESHOLD
    # every dropped column is explained by a kept column
    assert all(by in corr.columns_ and v > config.CORR_THRESHOLD for by, v in corr.dropped_by_.values())

    print(f"\npipeline on train ({X_train.shape[0]} rows), features after each step:")
    print(f"  raw                  {X_train.shape[1]}")
    print(f"  DropMissingConstant  {len(pipe.named_steps['drop'].columns_)}")
    print(f"  Imputer(knn)         {pipe.named_steps['impute'].n_features_in_}")
    print(f"  CorrelationFilter    {len(corr.columns_)}")
    print(corr.report())
    print(f"max |r| between kept columns on train: {np.nanmax(r):.3f}")
    print(f"test after pipeline: {Xp_test.shape}")


if __name__ == "__main__":
    test_drop_missing_constant()
    test_imputer()
    test_correlation_filter_pipeline()
    print("OK")
