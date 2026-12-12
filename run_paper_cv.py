"""Reproduction of the paper's pipeline (arXiv:2406.04533), as close as its text allows.

    secom-venv/bin/python run_paper_cv.py

1. All wafers, before cross-validation (GlobalPreprocessor):
   drop columns > 50 % missing -> KNN imputation -> drop constant columns -> correlation filter
2. StratifiedKFold(CV_SPLITS, shuffle=True, random_state=SEED) on all wafers; no separate test set
3. In every fold, fitted on the training part only:
   Eq. 3 scaling (PaperScaler) -> voting feature selection (USE_SFS) ->
   resampling (scenario I / II / III) -> 6 models; scored on the fold's test part
4. Mean +- std over the folds for every scenario x model, next to the paper's Tables 1-3

Note: step 1 is fitted on all wafers, the test parts of the folds included, because
that is how the paper describes it. It uses no labels.

Outputs (in config.RESULTS_DIR):
    results_paper_cv.csv                    one row per fold x scenario x model
    results_paper_cv_summary.csv            mean and std over the folds, next to the paper
    selected_features_paper_cv.json         features kept by VotingSelector in each fold
"""
import json
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", message=".*'probability' parameter was deprecated.*")
warnings.filterwarnings("ignore", message=".*Features .* are constant.*")
warnings.filterwarnings("ignore", message=".*invalid value encountered in divide.*")

import config
from data import load_secom
from feature_selection import VotingSelector
from metrics import METRICS, evaluate
from models import make_models
from paper_results import paper_table
from preprocess import GlobalPreprocessor, PaperScaler
from resampling import SCENARIOS, resample


def main():
    out_dir = ROOT / config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    # 1. all wafers, before cross-validation
    X_raw, y, _ = load_secom()
    glob = GlobalPreprocessor().fit(X_raw)
    X = glob.transform(X_raw)
    print(glob.report() + "  (paper: 204 after the correlation filter)")
    print(f"{X.shape[0]} wafers, {int(y.sum())} fails; {config.CV_SPLITS}-fold stratified CV, "
          f"USE_SFS={config.USE_SFS}\n")

    # 2. stratified 5-fold CV on all wafers
    cv = StratifiedKFold(n_splits=config.CV_SPLITS, shuffle=True, random_state=config.SEED)
    rows, features = [], []
    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        t0 = time.perf_counter()
        X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        assert X_tr.index.intersection(X_te.index).empty

        # 3. fitted on the training part only
        scaler = PaperScaler().fit(X_tr)
        Xs_tr, Xs_te = scaler.transform(X_tr), scaler.transform(X_te)
        sel = VotingSelector(verbose=False).fit(Xs_tr, y_tr)
        Xv_tr, Xv_te = sel.transform(Xs_tr), sel.transform(Xs_te)
        features.append({"fold": fold, "n_features": len(sel.columns_), "features": sel.columns_,
                         "per_method": {m: len(c) for m, c in sel.selected_.items()},
                         "failed": sel.failed_, "selector_cache": sel.cache_})
        t_sel = time.perf_counter() - t0

        for scenario in SCENARIOS:
            X_res, y_res = resample(Xv_tr, y_tr, scenario, seed=config.SEED, verbose=False)
            for name, model in make_models(config.SEED).items():
                model.fit(X_res, y_res)
                rows.append({"fold": fold, "scenario": scenario, "model": name,
                             "n_features": len(sel.columns_), **evaluate(model, Xv_te, y_te)})

        pd.DataFrame(rows).to_csv(out_dir / "results_paper_cv.csv", index=False)   # progress
        (out_dir / "selected_features_paper_cv.json").write_text(json.dumps(features, indent=1))
        print(f"[fold {fold}/{config.CV_SPLITS}] train {len(tr)} ({int(y_tr.sum())} fails), "
              f"test {len(te)} ({int(y_te.sum())} fails), {len(sel.columns_)} features "
              f"(cache {sel.cache_}{', failed: ' + ', '.join(sel.failed_) if sel.failed_ else ''}) | "
              f"selection {t_sel:5.0f} s, models {time.perf_counter() - t0 - t_sel:4.0f} s")

    # 4. mean +- std over the folds, next to the paper
    results = pd.DataFrame(rows)
    g = results.groupby(["scenario", "model"])[list(METRICS)]
    mean, std, paper = g.mean(), g.std(), paper_table()
    summary = pd.concat({"mean": mean, "std": std, "paper": paper}, axis=1)
    summary = summary[[(s, m) for m in METRICS for s in ("mean", "std", "paper")]]
    summary.columns = [f"{m}_{s}" for s, m in summary.columns]
    summary.to_csv(out_dir / "results_paper_cv_summary.csv")

    show = pd.DataFrame(index=mean.index)
    for m in METRICS:
        show[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(mean[m], std[m])]
        show[f"论文 {m}"] = paper[m].reindex(mean.index).map(lambda v: "-" if pd.isna(v) else f"{v:.2f}")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(f"\n=== {config.CV_SPLITS}-fold stratified CV, mean ± std over the folds, next to the paper ===")
        print(show.to_string())
    print(f"\nsaved results_paper_cv.csv, results_paper_cv_summary.csv, selected_features_paper_cv.json "
          f"({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
