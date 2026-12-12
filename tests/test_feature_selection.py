"""Checks for src/feature_selection.py. Run from the project root:

    secom-venv/bin/python tests/test_feature_selection.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from feature_selection import VotingSelector
from helpers import scaled_first_fold


def test_voting_selector():
    # fold 1 of the paper's CV, after GlobalPreprocessor and PaperScaler
    Xp_train, Xp_test, y_train, y_test = scaled_first_fold()

    print(f"\nVotingSelector on train {Xp_train.shape}, {int(y_train.sum())} fails:")
    start = time.perf_counter()
    # SFS off here to keep the test fast (about 2 min more with SFS); run_paper_cv.py uses config.USE_SFS
    sel = VotingSelector(use_sfs=False).fit(Xp_train, y_train)       # fit on the training part only
    total = time.perf_counter() - start

    Xs_train, Xs_test = sel.transform(Xp_train), sel.transform(Xp_test)
    assert list(Xs_test.columns) == list(Xs_train.columns) == sel.columns_
    assert Xs_test.shape[0] == Xp_test.shape[0]
    assert (sel.votes_[sel.columns_] >= config.MIN_VOTES).all()
    assert sel.votes_.max() <= len(sel.selected_)

    print("\n" + sel.summary())
    print(f"\ntotal VotingSelector.fit time: {total:.1f} s")
    print(f"train {Xp_train.shape} -> {Xs_train.shape}, test {Xp_test.shape} -> {Xs_test.shape}")


if __name__ == "__main__":
    test_voting_selector()
    print("OK")
