"""Shared test data: the first fold of the paper's 5-fold stratified CV."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.model_selection import StratifiedKFold

import config
from data import load_secom
from preprocess import GlobalPreprocessor, PaperScaler


def first_fold(preprocessed=True):
    """X_tr, X_te, y_tr, y_te of fold 1, as in run_paper_cv.py.

    preprocessed=True: GlobalPreprocessor on all wafers first (the paper's step 1);
    preprocessed=False: raw data with NaN, to test the single preprocessing steps.
    """
    X, y, _ = load_secom()
    if preprocessed:
        X = GlobalPreprocessor().fit_transform(X)
    cv = StratifiedKFold(n_splits=config.CV_SPLITS, shuffle=True, random_state=config.SEED)
    tr, te = next(cv.split(X, y))
    return X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]


def scaled_first_fold():
    """Fold 1 after GlobalPreprocessor and PaperScaler fitted on the training part."""
    X_tr, X_te, y_tr, y_te = first_fold()
    scaler = PaperScaler().fit(X_tr)
    return scaler.transform(X_tr), scaler.transform(X_te), y_tr, y_te
