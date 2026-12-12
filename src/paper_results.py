"""Numbers reported by Farrag, Ghali, Jin (2024), arXiv:2406.04533 v1 (HTML version).

Tables 1-3 give BalAcc, Precision, Recall and FAR for 6 models x 3 scenarios.
AUC is not in the tables; the text gives only XGB in scenario III (0.95).
Known inconsistencies in the paper:
  - XGB scenario III recall is 0.96 in Table 3 but "93%" in the text.
  - BalAcc should equal (Recall + 1 - FAR) / 2; for XGB scenario III that is
    0.965, not the reported 0.81.
"""
import pandas as pd

# (scenario, model): (BalAcc, Precision, Recall, FAR, AUC); model names as in models.py
_ROWS = {
    # Table 1: scenario I, no resampling
    ("I", "LR"): (0.50, 0.50, 0.10, 0.01, None),
    ("I", "SVC"): (0.71, 0.50, 0.59, 0.04, None),
    ("I", "DT"): (0.82, 0.79, 0.76, 0.01, None),
    ("I", "RF"): (0.50, 1.00, 0.17, 0.00, None),
    ("I", "GB"): (0.83, 0.66, 0.79, 0.04, None),
    ("I", "XGB"): (0.81, 0.89, 0.83, 0.01, None),
    # Table 2: scenario II, SMOTE
    ("II", "LR"): (0.50, 0.40, 0.69, 0.07, None),
    ("II", "SVC"): (0.55, 0.49, 0.72, 0.05, None),
    ("II", "DT"): (0.86, 0.53, 0.83, 0.05, None),
    ("II", "RF"): (0.53, 0.83, 0.66, 0.00, None),
    ("II", "GB"): (0.83, 0.80, 0.83, 0.01, None),
    ("II", "XGB"): (0.81, 0.79, 0.90, 0.01, None),
    # Table 3: scenario III, SMOTE + random undersampling
    ("III", "LR"): (0.50, 0.34, 0.66, 0.08, None),
    ("III", "SVC"): (0.55, 0.46, 0.76, 0.06, None),
    ("III", "DT"): (0.88, 0.48, 0.86, 0.06, None),
    ("III", "RF"): (0.53, 0.83, 0.83, 0.00, None),
    ("III", "GB"): (0.83, 0.62, 0.90, 0.04, None),
    ("III", "XGB"): (0.81, 0.66, 0.96, 0.03, 0.95),
}


def paper_table():
    """DataFrame indexed by (scenario, model) with columns BalAcc, Precision, Recall, FAR, AUC."""
    df = pd.DataFrame.from_dict(_ROWS, orient="index",
                                columns=["BalAcc", "Precision", "Recall", "FAR", "AUC"]).astype(float)
    df.index = pd.MultiIndex.from_tuples(df.index, names=["scenario", "model"])
    return df
