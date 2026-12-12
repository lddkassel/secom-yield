"""Single-split evaluation, the way the paper reports its tables.

    secom-venv/bin/python run_single_split.py                     # config.SPLIT_METHOD
    secom-venv/bin/python run_single_split.py --split stratified

Uses the 70/30 split from data.load_split: by time or random stratified
(config.SPLIT_METHOD, or --split time|stratified); config.PREPROCESS_MODE applies. On the whole 70 % train split:
    Preprocessor.fit -> VotingSelector.fit -> resample(scenario) -> model.fit
then every scenario x model is evaluated once on the 30 % test split, next to
the numbers in the paper's Tables 1-3.

Note: this scores all 18 combinations on the test split. Do not use these test
numbers to choose the scenario, model or any config value; choose those with
run_cv.py. After this run the test split is no longer an untouched hold-out
for that choice.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", message=".*Early stopping criterion not reached.*")
warnings.filterwarnings("ignore", message=".*'probability' parameter was deprecated.*")

import config
from data import load_split
from feature_selection import VotingSelector
from metrics import METRICS, evaluate
from models import make_models
from paper_results import paper_table
from preprocess import Preprocessor
from resampling import SCENARIOS, resample


def evaluate_split(seed, verbose=True):
    """Fit the whole pipeline on train and score all scenario x model on test.

    `seed` drives every random part: the stratified split (if config.SPLIT_METHOD is
    "stratified"), VotingSelector, resampling and the models. Returns one row per
    scenario x model.
    """
    X_train, X_test, y_train, y_test, ts_train, ts_test = load_split(verbose=verbose, seed=seed)
    assert X_train.index.intersection(X_test.index).empty
    if verbose:
        print(f"split: {config.SPLIT_METHOD}, seed {seed}; train {ts_train.min()} .. {ts_train.max()}, "
              f"test {ts_test.min()} .. {ts_test.max()}")
        print(f"train {X_train.shape}, {int(y_train.sum())} fails | test {X_test.shape}, "
              f"{int(y_test.sum())} fails\n")

    # fitted on the whole train split only
    prep = Preprocessor().fit(X_train)
    Xp_train, Xp_test = prep.transform(X_train), prep.transform(X_test)
    sel = VotingSelector(random_state=seed, verbose=False).fit(Xp_train, y_train)
    Xs_train, Xs_test = sel.transform(Xp_train), sel.transform(Xp_test)
    if verbose:
        print(prep.report())
        print(f"VotingSelector: {len(sel.columns_)} features kept (paper: 81), cache {sel.cache_}, "
              f"SFS {sel.use_sfs}\n")

    rows = []
    for scenario in SCENARIOS:
        X_res, y_res = resample(Xs_train, y_train, scenario, seed=seed, verbose=verbose)
        for name, model in make_models(seed).items():
            model.fit(X_res, y_res)
            rows.append({"seed": seed, "scenario": scenario, "model": name, "n_features": len(sel.columns_),
                         "test_fails": int(y_test.sum()), **evaluate(model, Xs_test, y_test)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("time", "stratified"), default=config.SPLIT_METHOD,
                        help="train/test split (default: config.SPLIT_METHOD = %(default)s)")
    args = parser.parse_args()
    config.SPLIT_METHOD = args.split          # also part of the VotingSelector cache key

    start = time.perf_counter()
    ours = evaluate_split(config.SEED).drop(columns=["seed", "test_fails"]).set_index(["scenario", "model"])
    paper = paper_table().add_prefix("paper_")
    table = ours.join(paper)
    order = [c for m in METRICS for c in (m, f"paper_{m}")] + ["TP", "FN", "FP", "TN", "n_features"]
    table = table[order]

    out = ROOT / config.RESULTS_DIR / f"results_single_split_{config.SPLIT_METHOD}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out)

    show = table[[c for m in METRICS for c in (m, f"paper_{m}")] + ["TP", "FN", "FP", "TN"]].copy()
    show.columns = [c.replace("paper_", "论文 ") for c in show.columns]
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\n=== test split (30 %), ours vs. paper (paper AUC only given for XGB, scenario III) ===")
        print(show.round(3).to_string(na_rep="-"))
    print(f"\nsaved {out.relative_to(ROOT)} ({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
