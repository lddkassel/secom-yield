"""Checks for src/feature_selection.py. Run from the project root:

    secom-venv/bin/python tests/test_feature_selection.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config
from data import load_split
from feature_selection import VotingSelector
from preprocess import Preprocessor


def test_voting_selector():
    X_train, X_test, y_train, y_test, *_ = load_split()

    prep = Preprocessor().fit(X_train)                  # fit on train only
    Xp_train, Xp_test = prep.transform(X_train), prep.transform(X_test)
    print(prep.report())

    print(f"\nVotingSelector on train {Xp_train.shape}, {int(y_train.sum())} fails:")
    start = time.perf_counter()
    sel = VotingSelector().fit(Xp_train, y_train)       # fit on train only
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
