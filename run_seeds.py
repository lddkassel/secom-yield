"""Repeat the single-split evaluation with a stratified 70/30 split for several seeds.

    secom-venv/bin/python run_seeds.py

For every seed in config.SEEDS: stratified 70/30 split with that seed, then the
whole pipeline fitted on train (VotingSelector, resampling and models also use
that seed) and every scenario x model scored once on that seed's test split.
Shows how much a single split's result depends on which wafers land in test.

Outputs (in config.RESULTS_DIR):
    results_seeds_stratified.csv          one row per seed x scenario x model
    results_seeds_stratified_summary.csv  mean, std, min, max over the seeds, next to the paper
"""
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", message=".*Early stopping criterion not reached.*")
warnings.filterwarnings("ignore", message=".*'probability' parameter was deprecated.*")
warnings.filterwarnings("ignore", message=".*Features .* are constant.*")
warnings.filterwarnings("ignore", message=".*invalid value encountered in divide.*")

import config
from metrics import METRICS
from paper_results import paper_table
from run_single_split import evaluate_split


def main():
    config.SPLIT_METHOD = "stratified"
    out_dir = ROOT / config.RESULTS_DIR
    start = time.perf_counter()

    runs = []
    for seed in config.SEEDS:
        t = time.perf_counter()
        df = evaluate_split(seed, verbose=False)
        runs.append(df)
        print(f"seed {seed}: {df['n_features'].iloc[0]} features, {df['test_fails'].iloc[0]} test fails, "
              f"{time.perf_counter() - t:.0f} s")
    results = pd.concat(runs, ignore_index=True)
    results.to_csv(out_dir / "results_seeds_stratified.csv", index=False)

    g = results.groupby(["scenario", "model"])[list(METRICS)]
    summary = pd.concat({"mean": g.mean(), "std": g.std(), "min": g.min(), "max": g.max()}, axis=1)
    summary = summary.swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False)
    paper = paper_table()
    paper.columns = pd.MultiIndex.from_product([paper.columns, ["paper"]])
    summary = summary.join(paper)[[(m, s) for m in METRICS for s in ("mean", "std", "min", "max", "paper")]]
    summary.to_csv(out_dir / "results_seeds_stratified_summary.csv")

    with pd.option_context("display.width", 250, "display.max_columns", 40):
        for metric in METRICS:
            print(f"\n=== {metric} over {len(config.SEEDS)} seeds (stratified 70/30) ===")
            print(summary[metric].round(3).to_string(na_rep="-"))
    print(f"\nsaved results_seeds_stratified.csv and results_seeds_stratified_summary.csv "
          f"({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
