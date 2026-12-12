"""Checks for src/preprocess.py. Run from the project root:

    secom-venv/bin/python tests/test_preprocess.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config
from data import load_split
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from preprocess import (CorrelationFilter, DropMissingConstant, GlobalPreprocessor, Imputer,
                        PaperScaler, Preprocessor)


def test_drop_missing_constant():
    X_train, X_test, *_ = load_split()

    step = DropMissingConstant().fit(X_train)      # fit on train only
    Xt_train = step.transform(X_train)
    Xt_test = step.transform(X_test)

    assert Xt_test.shape[0] == X_test.shape[0], "test row count changed"
    assert list(Xt_test.columns) == list(Xt_train.columns), "test columns differ from train"
    assert list(Xt_train.columns) == step.columns_
    assert not set(step.dropped_missing_) & set(step.dropped_constant_)
    assert len(step.columns_) + len(step.dropped_missing_) + len(step.dropped_constant_) == X_train.shape[1]

    print(f"train {X_train.shape} -> {Xt_train.shape}, test {X_test.shape} -> {Xt_test.shape}")
    print(step.report())
    print("dropped for missing:", step.dropped_missing_)
    return step


def test_imputer():
    X_train, X_test, *_ = load_split()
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
    X_train, X_test, *_ = load_split()

    pipe = Pipeline([
        ("drop", DropMissingConstant()),
        ("scale", PaperScaler()),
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
    if corr.method == "kept":   # every dropped column is explained by a kept column
        assert all(by in corr.columns_ and v > config.CORR_THRESHOLD for by, v in corr.dropped_by_.values())

    print(f"\npipeline on train ({X_train.shape[0]} rows), features after each step:")
    print(f"  raw                  {X_train.shape[1]}")
    print(f"  DropMissingConstant  {len(pipe.named_steps['drop'].columns_)}")
    print(f"  PaperScaler          {pipe.named_steps['scale'].n_features_in_}")
    print(f"  Imputer(knn)         {pipe.named_steps['impute'].n_features_in_}")
    print(f"  CorrelationFilter    {len(corr.columns_)}")
    print(corr.report())
    print(f"max |r| between kept columns on train: {np.nanmax(r):.3f}")
    print(f"test after pipeline: {Xp_test.shape}")

    # the other rule on the same imputed data, for comparison
    X_imp = Pipeline(pipe.steps[:-1]).transform(X_train)
    for method in CorrelationFilter.METHODS:
        f = CorrelationFilter(method=method).fit(X_imp)
        print(f"  method={method}: {len(f.columns_)} kept")
    kept_cols = set(CorrelationFilter(method="kept").fit(X_imp).columns_)
    any_cols = set(CorrelationFilter(method="any").fit(X_imp).columns_)
    assert any_cols <= kept_cols, "'any' should only drop more columns than 'kept'"


def test_paper_scaler():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 6.0], "const": [4.0, 4.0, 4.0, 4.0]})
    out = PaperScaler().fit(df).transform(df)
    assert np.allclose(out["a"], 0.5 + (df["a"] - 3.0) / 5.0)       # mean 3, max - min = 5
    assert np.allclose(out["const"], 0.5)                             # max == min -> denominator 1

    # NaN is ignored in fit and kept in transform
    df_nan = pd.DataFrame({"a": [1.0, np.nan, 3.0, 6.0, np.nan]})
    out = PaperScaler().fit(df_nan).transform(df_nan)
    expected = 0.5 + (df_nan["a"] - np.nanmean(df_nan["a"])) / 5.0  # nanmean 10/3, range 5
    assert np.allclose(out["a"], expected, equal_nan=True)
    assert out["a"].isna().tolist() == df_nan["a"].isna().tolist()


def test_preprocessor():
    X_train, X_test, *_ = load_split()

    prep = Preprocessor().fit(X_train)                  # fit on train only
    Xp_train = prep.transform(X_train)
    Xp_test = prep.transform(X_test)

    assert list(Xp_test.columns) == list(Xp_train.columns)
    assert Xp_test.shape[0] == X_test.shape[0]
    assert not Xp_test.isna().any().any()
    assert not Xp_train.isna().any().any()

    s = prep.steps
    print(f"\nPREPROCESS_MODE = {config.PREPROCESS_MODE}")
    print(prep.report())
    if prep.mode == "before_split":
        # only the scaler is fitted on train: every train column has mean 0.5 and range 1
        assert list(s) == ["scale"]
        # every train column has mean 0.5 and range 1; a column that is constant on
        # train (it varied on all data) gets denominator 1, so range 0
        constant = X_train.nunique() <= 1
        assert np.allclose(Xp_train.mean(), 0.5)
        assert np.allclose((Xp_train.max() - Xp_train.min())[~constant], 1.0)
        assert np.allclose((Xp_train.max() - Xp_train.min())[constant], 0.0)
        print(f"columns constant on train (not on all data): {list(X_train.columns[constant])}")
    else:
        # the scaler step on train, before imputation: observed values have mean 0.5, range 1
        scaled_train = s["scale"].transform(s["drop"].transform(X_train))
        assert np.allclose(scaled_train.mean(skipna=True), 0.5)
        assert np.allclose(scaled_train.max() - scaled_train.min(), 1.0)
        assert scaled_train.isna().sum().sum() == s["drop"].transform(X_train).isna().sum().sum()
        print("features after each step:")
        print(f"  input                {X_train.shape[1]}")
        print(f"  DropMissingConstant  {len(s['drop'].columns_)}")
        print(f"  PaperScaler          {s['scale'].n_features_in_}")
        print(f"  Imputer({prep.impute_method})         {s['impute'].n_features_in_}")
        print(f"  CorrelationFilter    {len(s['corr'].columns_)}  (method={prep.corr_method})")
    print(f"NaN after Preprocessor: train {int(Xp_train.isna().sum().sum())}, test {int(Xp_test.isna().sum().sum())}")
    for name, d in (("train", Xp_train), ("test", Xp_test)):
        v = d.to_numpy()
        print(f"{name:>5} {d.shape}: min {v.min():.4f}, max {v.max():.4f}, mean {v.mean():.4f}")
    print(f"train column means: min {Xp_train.mean().min():.6f}, max {Xp_train.mean().max():.6f}")
    outside = ((Xp_test < Xp_train.min()) | (Xp_test > Xp_train.max())).to_numpy().mean()
    print(f"test cells outside the train range of their column: {outside:.2%}")


def test_global_preprocessor():
    from data import load_secom
    X, y, ts = load_secom()
    g = GlobalPreprocessor().fit(X)
    Xg = g.transform(X)
    s = g.steps
    assert not Xg.isna().any().any()
    assert list(s) == ["drop_missing", "impute", "drop_constant", "corr"]
    assert len(s["drop_missing"].dropped_constant_) == 0 and len(s["drop_constant"].dropped_missing_) == 0
    assert (Xg.nunique() > 1).all()
    r = np.abs(np.corrcoef(Xg.to_numpy(), rowvar=False))
    np.fill_diagonal(r, 0)
    assert np.nanmax(r) <= config.CORR_THRESHOLD
    print("\n" + g.report())
    print(f"  dropped: {len(s['drop_missing'].dropped_missing_)} missing, "
          f"{len(s['drop_constant'].dropped_constant_)} constant, {len(s['corr'].dropped_)} correlated")


if __name__ == "__main__":
    test_drop_missing_constant()
    test_imputer()
    test_correlation_filter_pipeline()
    test_paper_scaler()
    test_preprocessor()
    test_global_preprocessor()
    print("OK")
