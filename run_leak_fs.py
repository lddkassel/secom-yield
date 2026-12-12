"""LEAKAGE EXPERIMENT, not our method: feature selection on ALL wafers, test labels included.

    secom-venv/bin/python run_leak_fs.py

Purpose: check whether the paper's numbers (scenario I in particular, where the
SMOTE-before-split leak does not apply) could come from choosing the features
with the labels of all wafers, before the train/test split.

For every seed in config.SEEDS:
  1. all wafers, preprocessed as usual before the split (config.PREPROCESS_MODE)
  2. LEAK: Preprocessor + VotingSelector fitted on ALL wafers and labels
  3. random stratified 70/30 split (same seed, same split as run_seeds.py)
  4. everything else as in the correct pipeline: Preprocessor fitted on train,
     the leaked feature list applied, resampling of train only, models trained on
     train and scored on test
The correct baseline (feature selection on train only) is run_seeds.py,
results_seeds_stratified.csv, which uses the same splits.

Outputs (in config.RESULTS_DIR):
    results_leak_fs.csv          one row per seed x scenario x model
    results_leak_fs_summary.csv  mean / std over the seeds, next to the correct baseline and the paper
"""
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", message=".*Early stopping criterion not reached.*")
warnings.filterwarnings("ignore", message=".*'probability' parameter was deprecated.*")
warnings.filterwarnings("ignore", message=".*Features .* are constant.*")
warnings.filterwarnings("ignore", message=".*invalid value encountered in divide.*")

import config
from feature_selection import VotingSelector
from metrics import METRICS, evaluate
from models import make_models
from paper_results import paper_table
from preprocess import Preprocessor
from resampling import SCENARIOS, resample
from run_leak_smote import preprocess_all


def main():
    out_dir = ROOT / config.RESULTS_DIR
    start = time.perf_counter()
    X_all, y_all = preprocess_all()
    print(f"all wafers after preprocessing ({config.PREPROCESS_MODE}): {X_all.shape}, {int(y_all.sum())} fails")

    rows = []
    for seed in config.SEEDS:
        t = time.perf_counter()
        # LEAK: features chosen with every wafer's label, test wafers included
        Xp_all = Preprocessor().fit_transform(X_all)
        leaked = VotingSelector(random_state=seed, verbose=False).fit(Xp_all, y_all).columns_

        # same stratified split as data.stratified_split / run_seeds.py
        idx_tr, idx_te = train_test_split(X_all.index, test_size=config.TEST_SIZE, stratify=y_all,
                                          random_state=seed)
        X_tr, X_te, y_tr, y_te = X_all.loc[idx_tr], X_all.loc[idx_te], y_all.loc[idx_tr], y_all.loc[idx_te]

        # correct from here on: fitted on train only
        prep = Preprocessor().fit(X_tr)
        Xs_tr, Xs_te = prep.transform(X_tr)[leaked], prep.transform(X_te)[leaked]
        for scenario in SCENARIOS:
            X_res, y_res = resample(Xs_tr, y_tr, scenario, seed=seed, verbose=False)
            for name, model in make_models(seed).items():
                model.fit(X_res, y_res)
                rows.append({"seed": seed, "scenario": scenario, "model": name, "n_features": len(leaked),
                             "test_fails": int(y_te.sum()), **evaluate(model, Xs_te, y_te)})
        print(f"seed {seed}: {len(leaked)} features chosen on all wafers, {int(y_te.sum())} test fails, "
              f"{time.perf_counter() - t:.0f} s")

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "results_leak_fs.csv", index=False)

    leak = results.groupby(["scenario", "model"])[list(METRICS)].mean()
    correct = pd.read_csv(out_dir / "results_seeds_stratified.csv").groupby(["scenario", "model"])[list(METRICS)].mean()
    paper = paper_table()
    table = pd.concat({"correct": correct, "leak_fs": leak, "paper": paper}, axis=1)
    table = table[[(s, m) for m in METRICS for s in ("correct", "leak_fs", "paper")]]
    table.to_csv(out_dir / "results_leak_fs_summary.csv")

    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(f"\n=== mean over {len(config.SEEDS)} seeds, stratified 70/30: "
              f"correct = selection on train only, leak_fs = selection on all wafers ===")
        print(table.round(3).to_string(na_rep="-"))
    print(f"\nsaved results_leak_fs.csv and results_leak_fs_summary.csv ({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
