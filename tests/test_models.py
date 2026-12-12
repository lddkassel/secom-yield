"""Checks for src/models.py and src/metrics.py. Run from the project root:

    secom-venv/bin/python tests/test_models.py

The smoke test only checks that the code runs end to end. It scores on a
validation slice of the training split and never touches the held-out test
split, which is used once, at the very end.
"""
import math
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore", message=".*Early stopping criterion not reached.*")

import config
from data import load_split
from feature_selection import VotingSelector
from metrics import METRICS, evaluate
from models import make_models
from preprocess import Preprocessor
from resampling import resample


class FixedPredictions:
    """Stand-in model with fixed predict() / predict_proba() output, to test evaluate() by hand."""

    def __init__(self, y_pred, p_fail=None):
        self.y_pred = np.asarray(y_pred)
        self.p_fail = np.asarray(p_fail if p_fail is not None else y_pred, dtype=float)

    def predict(self, X):
        return self.y_pred

    def predict_proba(self, X):
        return np.column_stack([1 - self.p_fail, self.p_fail])


def check_against_definitions(result):
    """Every metric must equal its definition, computed from the counts."""
    tp, fn, fp, tn = result["TP"], result["FN"], result["FP"], result["TN"]
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    assert math.isclose(result["Recall"], recall), (result["Recall"], recall)
    assert math.isclose(result["Precision"], precision), (result["Precision"], precision)
    assert math.isclose(result["BalAcc"], (recall + specificity) / 2), result["BalAcc"]
    far = fp / (fp + tn) if fp + tn else 0.0
    assert math.isclose(result["FAR"], far), (result["FAR"], far)
    assert math.isclose(result["FAR"], 1 - specificity) or tn + fp == 0


def test_make_models():
    models = make_models(config.SEED)
    assert list(models) == ["LR", "SVC", "DT", "RF", "GB", "XGB"]
    for name, m in models.items():
        params = m.get_params()
        assert params["random_state"] == config.SEED, name
        assert params.get("class_weight") is None, name
        assert params.get("scale_pos_weight") is None, name


def test_evaluate_by_hand():
    # 10 wafers: 4 fail, 6 pass
    y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 1, 0, 0, 0, 0]       # TP 3, FN 1, FP 2, TN 4
    # fail scores: fails 0.9 0.8 0.7 0.2, passes 0.6 0.55 0.3 0.1 0.1 0.05
    # pairs (fail, pass) ranked right: 6 + 6 + 6 + 3 = 21 of 24 -> AUC 0.875
    p_fail = [0.9, 0.8, 0.7, 0.2, 0.6, 0.55, 0.3, 0.1, 0.1, 0.05]
    r = evaluate(FixedPredictions(y_pred, p_fail), None, y_true)
    assert (r["TP"], r["FN"], r["FP"], r["TN"]) == (3, 1, 2, 4)
    assert math.isclose(r["Recall"], 3 / 4)
    assert math.isclose(r["Precision"], 3 / 5)
    assert math.isclose(r["BalAcc"], (3 / 4 + 4 / 6) / 2)
    assert math.isclose(r["FAR"], 2 / 6)
    assert math.isclose(r["AUC"], 21 / 24)
    check_against_definitions(r)

    # never predicts fail: precision is 0 (zero_division=0), recall 0, BalAcc 0.5
    r = evaluate(FixedPredictions([0] * 10), None, y_true)
    assert (r["TP"], r["FN"], r["FP"], r["TN"]) == (0, 4, 0, 6)
    assert r["Precision"] == 0 and r["Recall"] == 0 and math.isclose(r["BalAcc"], 0.5)
    assert r["FAR"] == 0 and math.isclose(r["AUC"], 0.5)      # constant score: AUC 0.5
    check_against_definitions(r)


def test_smoke_xgb_scenario_iii():
    X_train, X_test, y_train, y_test, *_ = load_split()
    del X_test, y_test                                    # held-out test split: not used here

    # validation slice of the training split, stratified on the label
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=config.SEED)

    # everything fitted on X_fit only; X_val is only transformed / predicted
    prep = Preprocessor().fit(X_fit)
    Xp_fit, Xp_val = prep.transform(X_fit), prep.transform(X_val)
    sel = VotingSelector(verbose=False).fit(Xp_fit, y_fit)
    Xs_fit, Xs_val = sel.transform(Xp_fit), sel.transform(Xp_val)
    X_res, y_res = resample(Xs_fit, y_fit, "III", seed=config.SEED)

    model = make_models(config.SEED)["XGB"].fit(X_res, y_res)
    result = evaluate(model, Xs_val, y_val)

    assert set(result) == set(METRICS) | {"TP", "FN", "FP", "TN"}
    assert result["TP"] + result["FN"] == int(y_val.sum())
    assert result["FP"] + result["TN"] == int((y_val == 0).sum())
    check_against_definitions(result)

    print(f"\nsmoke test: XGB, scenario III, {Xs_fit.shape[1]} features, "
          f"fit on {len(y_fit)} rows, scored on validation {Xs_val.shape} ({int(y_val.sum())} fails)")
    for k, v in result.items():
        print(f"  {k:<9} {v:.4f}" if isinstance(v, float) else f"  {k:<9} {v}")


if __name__ == "__main__":
    test_make_models()
    test_evaluate_by_hand()
    test_smoke_xgb_scenario_iii()
    print("OK")
