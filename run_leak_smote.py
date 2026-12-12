"""LEAKAGE EXPERIMENT, not our method: resample BEFORE the train/test split.

    secom-venv/bin/python run_leak_smote.py

Purpose: check whether the paper's numbers could come from applying SMOTE (and,
in scenario III, undersampling) to all wafers before splitting. Then synthetic
fail wafers, interpolated between real fails, land in both train and test, so
test fails have near copies in train and the score is inflated.

For every seed in config.SEEDS and every scenario:
  1. all wafers, preprocessed as usual before the split (data.load_split logic,
     config.PREPROCESS_MODE) -- no train/test split yet
  2. resample ALL wafers with the scenario's ratios (SMOTE, then undersampling for III)
  3. random stratified 70/30 split of the resampled data
  4. Preprocessor + VotingSelector fitted on train, every model trained on train
     (no further resampling), scored on test
Each model is scored twice: on the whole leaky test split, and on the real
(non-synthetic) test wafers only.

Outputs (in config.RESULTS_DIR):
    results_leak_smote.csv          one row per seed x scenario x model x test set
    results_leak_smote_summary.csv  mean / std over the seeds, next to the paper
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", message=".*Early stopping criterion not reached.*")
warnings.filterwarnings("ignore", message=".*'probability' parameter was deprecated.*")
warnings.filterwarnings("ignore", message=".*Features .* are constant.*")
warnings.filterwarnings("ignore", message=".*invalid value encountered in divide.*")

import config
from data import load_secom
from feature_selection import VotingSelector
from metrics import METRICS, evaluate
from models import make_models
from paper_results import paper_table
from preprocess import DropMissingConstant, GlobalPreprocessor, Preprocessor
from resampling import SCENARIOS


def preprocess_all():
    """All wafers, with the part of preprocessing that config.PREPROCESS_MODE runs before the split."""
    X, y, _ = load_secom()
    if config.PREPROCESS_MODE == "before_split":
        X = GlobalPreprocessor().fit_transform(X)
    elif config.PREPROCESS_MODE == "drop_before_split":
        X = DropMissingConstant().fit_transform(X)
    if X.isna().any().any():
        # SMOTE needs complete data; in the other modes imputation only happens after the split
        raise ValueError("this experiment needs PREPROCESS_MODE='before_split' (imputed before the split)")
    return X.reset_index(drop=True), y.reset_index(drop=True)


def resample_all(X, y, scenario, seed):
    """Resample all wafers; returns X, y and a boolean Series marking synthetic rows."""
    synthetic = pd.Series(False, index=X.index)
    if scenario == "I":
        return X, y, synthetic
    ratio = config.SMOTE_RATIO_II if scenario == "II" else config.SMOTE_RATIO_III
    X_res, y_res = SMOTE(sampling_strategy=ratio, random_state=seed).fit_resample(X, y)
    synthetic = pd.Series(np.arange(len(X_res)) >= len(X), index=X_res.index)  # SMOTE appends new rows
    if scenario == "III":
        rus = RandomUnderSampler(sampling_strategy=config.UNDER_RATIO_III, random_state=seed)
        X_res, y_res = rus.fit_resample(X_res, y_res)
        synthetic = pd.Series(synthetic.to_numpy()[rus.sample_indices_], index=X_res.index)
    return X_res, pd.Series(np.asarray(y_res), index=X_res.index), synthetic


def main():
    out_dir = ROOT / config.RESULTS_DIR
    start = time.perf_counter()
    X_all, y_all = preprocess_all()
    print(f"all wafers after preprocessing ({config.PREPROCESS_MODE}): {X_all.shape}, {int(y_all.sum())} fails")

    rows = []
    for seed in config.SEEDS:
        t = time.perf_counter()
        for scenario in SCENARIOS:
            X, y, synthetic = resample_all(X_all, y_all, scenario, seed)
            idx_tr, idx_te = train_test_split(X.index, test_size=config.TEST_SIZE, stratify=y,
                                              random_state=seed)
            X_tr, X_te, y_tr, y_te = X.loc[idx_tr], X.loc[idx_te], y.loc[idx_tr], y.loc[idx_te]
            real_te = ~synthetic.loc[idx_te]

            prep = Preprocessor().fit(X_tr)
            Xp_tr, Xp_te = prep.transform(X_tr), prep.transform(X_te)
            sel = VotingSelector(random_state=seed, verbose=False).fit(Xp_tr, y_tr)
            Xs_tr, Xs_te = sel.transform(Xp_tr), sel.transform(Xp_te)

            info = {"seed": seed, "scenario": scenario, "n_features": len(sel.columns_),
                    "train_rows": len(y_tr), "train_fails": int(y_tr.sum()),
                    "test_fails": int(y_te.sum()), "test_fails_synthetic": int((y_te == 1)[~real_te].sum())}
            for name, model in make_models(seed).items():
                model.fit(Xs_tr, y_tr)
                rows.append({**info, "model": name, "test_set": "leaky (all test rows)",
                             **evaluate(model, Xs_te, y_te)})
                rows.append({**info, "model": name, "test_set": "real wafers only",
                             **evaluate(model, Xs_te[real_te], y_te[real_te])})
        last = rows[-1]
        print(f"seed {seed}: scenario {last['scenario']} test fails {last['test_fails']} "
              f"({last['test_fails_synthetic']} synthetic), {time.perf_counter() - t:.0f} s")

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "results_leak_smote.csv", index=False)

    summary = results.groupby(["test_set", "scenario", "model"])[list(METRICS)].agg(["mean", "std"])
    summary.to_csv(out_dir / "results_leak_smote_summary.csv")

    counts = (results.drop_duplicates(["seed", "scenario"]).groupby("scenario")
              [["train_rows", "train_fails", "test_fails", "test_fails_synthetic"]].mean().round(1))
    print("\nrows per scenario (mean over seeds):")
    print(counts.to_string())

    paper = paper_table()
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        for test_set in ("leaky (all test rows)", "real wafers only"):
            m = summary.loc[test_set].xs("mean", axis=1, level=1)
            table = pd.concat({"ours": m, "paper": paper}, axis=1)
            table = table[[(s, k) for k in METRICS for s in ("ours", "paper")]]
            print(f"\n=== SMOTE before split, test = {test_set}: mean over {len(config.SEEDS)} seeds ===")
            print(table.round(3).to_string(na_rep="-"))
    print(f"\nsaved results_leak_smote.csv and results_leak_smote_summary.csv ({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
