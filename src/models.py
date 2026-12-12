"""Classifiers for the SECOM reproduction (arXiv:2406.04533).

Default parameters plus random_state; no class_weight / scale_pos_weight,
class balance is handled by the resampling scenarios instead.
"""
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import config


def make_models(seed=config.SEED):
    """Return {name: unfitted model}, all seeded with `seed`."""
    return {
        "LR": LogisticRegression(max_iter=config.MODEL_LR_MAX_ITER, random_state=seed),
        "SVC": SVC(probability=True, random_state=seed),
        "DT": DecisionTreeClassifier(random_state=seed),
        "RF": RandomForestClassifier(n_jobs=-1, random_state=seed),
        "GB": GradientBoostingClassifier(random_state=seed),
        "XGB": XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=seed),
    }
