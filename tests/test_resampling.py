"""Checks for src/resampling.py. Run from the project root:

    secom-venv/bin/python tests/test_resampling.py
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore", message=".*Early stopping criterion not reached.*")

import config
from feature_selection import VotingSelector
from helpers import scaled_first_fold
from resampling import SCENARIOS, resample


def test_resample():
    Xp_train, _, y_train, _ = scaled_first_fold()                       # fold 1, training part
    sel = VotingSelector(use_sfs=False, verbose=False).fit(Xp_train, y_train)  # SFS off: faster test
    Xs_train = sel.transform(Xp_train)
    print(f"fold 1 training part after scaling + VotingSelector: {Xs_train.shape} (selector cache: {sel.cache_})\n")

    expected = {"I": y_train.sum() / (y_train == 0).sum(),
                "II": config.SMOTE_RATIO_II, "III": config.UNDER_RATIO_III}
    for scenario in SCENARIOS:
        X_res, y_res = resample(Xs_train, y_train, scenario, seed=config.SEED)
        n_fail, n_pass = int(y_res.sum()), int((y_res == 0).sum())
        ratio = n_fail / n_pass
        print(f"             fail/pass = {n_fail}/{n_pass} = {ratio:.4f} (expected {expected[scenario]:.4f})")

        assert abs(ratio - expected[scenario]) < 0.01, f"scenario {scenario}: ratio {ratio:.4f}"
        assert list(X_res.columns) == list(Xs_train.columns)
        assert len(X_res) == len(y_res)
        assert not X_res.isna().any().any()

    # scenario II only adds fails; scenario III ends with fewer passes than train had
    _, y_ii = resample(Xs_train, y_train, "II", verbose=False)
    _, y_iii = resample(Xs_train, y_train, "III", verbose=False)
    assert (y_ii == 0).sum() == (y_train == 0).sum()
    assert (y_iii == 0).sum() < (y_train == 0).sum()


if __name__ == "__main__":
    test_resample()
    print("OK")
