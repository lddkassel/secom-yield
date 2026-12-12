"""Evaluation metrics for the SECOM reproduction (arXiv:2406.04533). Positive class: 1 = fail."""
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score)

METRICS = ("BalAcc", "Precision", "Recall", "FAR", "AUC")


def evaluate(model, X, y):
    """Score a fitted model on (X, y).

    Returns a dict with
      BalAcc, Precision, Recall   from predict(), fail = positive class
      FAR = FP / (FP + TN)        false alarm rate: share of pass wafers flagged as fail
      AUC                         from predict_proba() of the fail class
    and the confusion matrix counts TP, FN, FP, TN.
    """
    y_pred = model.predict(X)
    y_score = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()

    return {
        "BalAcc": balanced_accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred, zero_division=0),
        "FAR": fp / (fp + tn) if fp + tn else 0.0,
        "AUC": roc_auc_score(y, y_score) if len(set(y)) == 2 else float("nan"),
        "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn),
    }
