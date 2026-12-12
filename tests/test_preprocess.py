"""Checks for src/preprocess.py. Run from the project root:

    secom-venv/bin/python tests/test_preprocess.py
"""
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore", message=".*Early stopping criterion not reached.*")

import numpy as np
import pandas as pd

import config
from data import load_secom
from helpers import first_fold
from preprocess import CorrelationFilter, DropMissingConstant, GlobalPreprocessor, Imputer, PaperScaler


def test_drop_missing_constant():
    X_tr, X_te, *_ = first_fold(preprocessed=False)
    step = DropMissingConstant().fit(X_tr)                 # fit on the training part only
    Xt_tr, Xt_te = step.transform(X_tr), step.transform(X_te)

    assert Xt_te.shape[0] == X_te.shape[0]
    assert list(Xt_te.columns) == list(Xt_tr.columns) == step.columns_
    assert not set(step.dropped_missing_) & set(step.dropped_constant_)
    assert len(step.columns_) + len(step.dropped_missing_) + len(step.dropped_constant_) == X_tr.shape[1]

    # the two switches GlobalPreprocessor uses
    only_missing = DropMissingConstant(drop_constant=False).fit(X_tr)
    only_constant = DropMissingConstant(drop_missing=False).fit(X_tr)
    assert only_missing.dropped_constant_ == [] and only_constant.dropped_missing_ == []
    print(step.report())


def test_imputer():
    X_tr, X_te, *_ = first_fold(preprocessed=False)
    drop = DropMissingConstant().fit(X_tr)
    X_tr, X_te = drop.transform(X_tr), drop.transform(X_te)
    print(f"\nimputing {X_tr.shape[1]} columns; NaN cells: train {int(X_tr.isna().sum().sum())}, "
          f"test {int(X_te.isna().sum().sum())}")
    for method in Imputer.METHODS:
        start = time.perf_counter()
        imp = Imputer(method=method).fit(X_tr)                # fit on the training part only
        Xi_tr, Xi_te = imp.transform(X_tr), imp.transform(X_te)
        assert not Xi_tr.isna().any().any() and not Xi_te.isna().any().any(), method
        assert list(Xi_te.columns) == list(X_te.columns) and Xi_te.index.equals(X_te.index)
        present = X_te.notna()
        assert (Xi_te[present] == X_te[present]).sum().sum() == present.sum().sum()  # observed values unchanged
        print(f"{method:>14}: {time.perf_counter() - start:6.2f} s")


def test_correlation_filter():
    X_tr, *_ = first_fold(preprocessed=False)
    X_tr = Imputer().fit_transform(DropMissingConstant().fit_transform(X_tr))
    for method in CorrelationFilter.METHODS:
        f = CorrelationFilter(method=method).fit(X_tr)
        r = np.abs(np.corrcoef(f.transform(X_tr).to_numpy(), rowvar=False))
        np.fill_diagonal(r, 0)
        assert np.nanmax(r) <= config.CORR_THRESHOLD, method
        if method == "kept":
            assert all(by in f.columns_ for by, _ in f.dropped_by_.values())
        print(f.report())


def test_paper_scaler():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 6.0], "const": [4.0, 4.0, 4.0, 4.0]})
    out = PaperScaler().fit(df).transform(df)
    assert np.allclose(out["a"], 0.5 + (df["a"] - 3.0) / 5.0)       # Eq. 3: mean 3, max - min = 5
    assert np.allclose(out["const"], 0.5)                             # max == min -> denominator 1

    df_nan = pd.DataFrame({"a": [1.0, np.nan, 3.0, 6.0, np.nan]})
    out = PaperScaler().fit(df_nan).transform(df_nan)
    assert np.allclose(out["a"], 0.5 + (df_nan["a"] - np.nanmean(df_nan["a"])) / 5.0, equal_nan=True)
    assert out["a"].isna().tolist() == df_nan["a"].isna().tolist()


def test_global_preprocessor():
    X, y, _ = load_secom()
    g = GlobalPreprocessor().fit(X)
    Xg, s = g.transform(X), g.steps
    assert list(s) == ["drop_missing", "impute", "drop_constant", "corr"]
    assert not Xg.isna().any().any()
    assert (Xg.nunique() > 1).all()
    r = np.abs(np.corrcoef(Xg.to_numpy(), rowvar=False))
    np.fill_diagonal(r, 0)
    assert np.nanmax(r) <= config.CORR_THRESHOLD
    print("\n" + g.report() + "  (paper: 28 missing, 116 constant, 204 after correlation)")
    print(f"  dropped: {len(s['drop_missing'].dropped_missing_)} missing, "
          f"{len(s['drop_constant'].dropped_constant_)} constant, {len(s['corr'].dropped_)} correlated")


def test_scaler_on_fold():
    X_tr, X_te, *_ = first_fold()
    scaler = PaperScaler().fit(X_tr)                          # fit on the training part only
    Xs_tr, Xs_te = scaler.transform(X_tr), scaler.transform(X_te)
    constant = X_tr.nunique() <= 1                           # can happen inside a fold
    assert np.allclose(Xs_tr.mean(), 0.5)
    assert np.allclose((Xs_tr.max() - Xs_tr.min())[~constant], 1.0)
    assert list(Xs_te.columns) == list(Xs_tr.columns) and not Xs_te.isna().any().any()
    print(f"\nfold 1 scaled: train {Xs_tr.shape} mean {Xs_tr.to_numpy().mean():.4f}, "
          f"test {Xs_te.shape} min {Xs_te.to_numpy().min():.3f} max {Xs_te.to_numpy().max():.3f}; "
          f"columns constant on the training part: {list(X_tr.columns[constant])}")


if __name__ == "__main__":
    test_drop_missing_constant()
    test_imputer()
    test_correlation_filter()
    test_paper_scaler()
    test_global_preprocessor()
    test_scaler_on_fold()
    print("OK")
