"""Cross-validation on the 70 % train split: every scenario x every model.

    secom-venv/bin/python run_cv.py

config.PREPROCESS_MODE decides what is fitted on all wafers before the 70/30
time split (see data.load_split); the rest is fitted inside each fold.
RepeatedStratifiedKFold(CV_SPLITS, CV_REPEATS, SEED) on the train split only.
In every fold, all fitting uses fold_train only:
    Preprocessor.fit -> VotingSelector.fit -> resample(scenario) -> model.fit
and fold_val is only transformed and scored. The 30 % test split is never touched.

Outputs (in config.RESULTS_DIR):
    results_cv.csv                   one row per repeat x fold x scenario x model
    selected_features_per_fold.json  features kept by VotingSelector in each fold
"""
import json
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", message=".*Early stopping criterion not reached.*")

import config
from data import load_split
from feature_selection import VotingSelector
from metrics import METRICS, evaluate
from models import make_models
from preprocess import Preprocessor
from resampling import SCENARIOS, resample


def check_fit_rows(X, forbidden, what):
    """Leak guard: the rows used to fit must not include validation or test rows."""
    overlap = X.index.intersection(forbidden)
    assert overlap.empty, f"{what}: {len(overlap)} validation/test rows used in fit"


def main():
    out_dir = ROOT / config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results_cv.csv"
    features_path = out_dir / "selected_features_per_fold.json"

    # config.PREPROCESS_MODE decides which preprocessing is fitted on all wafers before the
    # split (no labels used, but the test rows take part in those choices); see data.load_split
    X_train, X_test, y_train, y_test, *_ = load_split(verbose=True)
    test_index = X_test.index
    del X_test, y_test                       # the test split is not used below
    print(f"train {X_train.shape}, {int(y_train.sum())} fails; "
          f"CV {config.CV_SPLITS} folds x {config.CV_REPEATS} repeats, "
          f"{len(SCENARIOS)} scenarios x {len(make_models(config.SEED))} models, USE_SFS={config.USE_SFS}, "
          f"PREPROCESS_MODE={config.PREPROCESS_MODE}\n")

    cv = RepeatedStratifiedKFold(n_splits=config.CV_SPLITS, n_repeats=config.CV_REPEATS,
                                 random_state=config.SEED)
    n_folds = config.CV_SPLITS * config.CV_REPEATS
    rows, features = [], []
    start_all = time.perf_counter()

    for i, (tr, va) in enumerate(cv.split(X_train, y_train)):
        repeat, fold = i // config.CV_SPLITS + 1, i % config.CV_SPLITS + 1
        t0 = time.perf_counter()
        X_tr, X_va = X_train.iloc[tr], X_train.iloc[va]
        y_tr, y_va = y_train.iloc[tr], y_train.iloc[va]

        # the folds come from the train split only, and train/val never overlap
        assert X_tr.index.intersection(test_index).empty and X_va.index.intersection(test_index).empty
        assert X_tr.index.intersection(X_va.index).empty
        forbidden = X_va.index.union(test_index)

        # 1. preprocessing, fitted on fold_train
        check_fit_rows(X_tr, forbidden, "Preprocessor")
        prep = Preprocessor().fit(X_tr)
        Xp_tr, Xp_va = prep.transform(X_tr), prep.transform(X_va)

        # 2. feature selection, fitted on fold_train (cached by data + config)
        check_fit_rows(Xp_tr, forbidden, "VotingSelector")
        sel = VotingSelector(verbose=False).fit(Xp_tr, y_tr)
        Xs_tr, Xs_va = sel.transform(Xp_tr), sel.transform(Xp_va)

        # 3. features per fold
        features.append({"repeat": repeat, "fold": fold,
                         "n_after_preprocessing": int(Xp_tr.shape[1]),
                         "n_features": len(sel.columns_),
                         "features": sel.columns_, "selector_cache": sel.cache_})
        t_prep = time.perf_counter() - t0

        # 4. resample fold_train only, train each model, score on fold_val
        for scenario in SCENARIOS:
            check_fit_rows(Xs_tr, forbidden, f"resample {scenario}")
            X_res, y_res = resample(Xs_tr, y_tr, scenario, seed=config.SEED, verbose=False)
            for name, model in make_models(config.SEED).items():
                model.fit(X_res, y_res)
                # 5. one row per result
                rows.append({"repeat": repeat, "fold": fold, "scenario": scenario, "model": name,
                             "n_features": len(sel.columns_), **evaluate(model, Xs_va, y_va)})

        pd.DataFrame(rows).to_csv(csv_path, index=False)          # save progress after every fold
        features_path.write_text(json.dumps(features, indent=1))
        elapsed = time.perf_counter() - t0
        print(f"[{i + 1:>2}/{n_folds}] repeat {repeat} fold {fold}: train {len(tr)} ({int(y_tr.sum())} fails), "
              f"val {len(va)} ({int(y_va.sum())} fails), {len(sel.columns_)} features "
              f"(selector cache {sel.cache_}) | prep+select {t_prep:5.1f} s, "
              f"models {elapsed - t_prep:5.1f} s, total {elapsed:5.1f} s")

    results = pd.DataFrame(rows)
    print(f"\ndone in {time.perf_counter() - start_all:.0f} s: {len(results)} rows -> "
          f"{csv_path.relative_to(ROOT)}, features -> {features_path.relative_to(ROOT)}")

    summary = (results.groupby(["scenario", "model"])[list(METRICS)]
               .agg(["mean", "std"]).round(3))
    print("\nmean and std over the folds (validation, train split only):")
    print(summary.to_string())


if __name__ == "__main__":
    main()
