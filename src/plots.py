"""Plotting helpers for SECOM exploration."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.backends.backend_pdf import PdfPages

PASS, FAIL = "#2a78d6", "#eb6834"
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _hist_panel(ax, x, y, feature, bins, clip_quantiles):
    """One feature: pass and fail histograms, each scaled to area 1."""
    v = x.dropna()
    miss = x.isna().mean()
    miss_txt = "<0.1%" if 0 < miss < 0.001 else f"{miss:.1%}"
    ax.set_title(f"{feature}  ·  {miss_txt} missing" if miss > 0 else feature,
                 fontsize=8, loc="left", color=INK)
    ax.tick_params(labelsize=6, colors=INK_2, length=2)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    if v.nunique() <= 1:
        ax.text(0.5, 0.5, "constant" if len(v) else "all missing", transform=ax.transAxes,
                ha="center", va="center", fontsize=8, color=INK_2)
        return

    if clip_quantiles is None:
        lo, hi = v.min(), v.max()
    else:
        lo, hi = v.quantile(clip_quantiles[0]), v.quantile(clip_quantiles[1])
        if lo == hi:                      # heavy point mass: fall back to full range
            lo, hi = v.min(), v.max()
    edges = np.linspace(lo, hi, bins + 1)

    for cls, color in ((0, PASS), (1, FAIL)):
        vc = v[y.loc[v.index] == cls]
        vc = vc[(vc >= lo) & (vc <= hi)]
        if len(vc):
            ax.hist(vc, bins=edges, density=True, histtype="step", linewidth=1.5, color=color)

    notes = []
    mode_share = v.value_counts(normalize=True).iloc[0]
    if mode_share >= 0.5:                 # point mass: one value dominates
        n_other = int(round((1 - mode_share) * len(v)))
        mode = v.mode().iloc[0]
        notes.append(f"all but {n_other} = {mode:.3g}" if mode_share > 0.99
                     else f"{mode_share:.0%} = {mode:.3g}")
    n_out = int(((v < lo) | (v > hi)).sum())
    if n_out:
        notes.append(f"+{n_out} outside")
    if notes:
        ax.text(0.98, 0.95, "\n".join(notes), transform=ax.transAxes,
                ha="right", va="top", fontsize=6, color=INK_2)


def plot_feature_distributions(X, y, features=None, ncols=6, nrows=5, bins=40,
                               clip_quantiles=(0.005, 0.995)):
    """Yield one figure per page of feature histograms, split by class.

    clip_quantiles  x-range shown per panel. With the default, the 0.5% most
                    extreme values on each side are left out of the plot (their
                    count is printed in the panel). Use None for the full range.
    """
    features = list(X.columns if features is None else features)
    per_page = ncols * nrows
    for start in range(0, len(features), per_page):
        page = features[start:start + per_page]
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.0, nrows * 1.55),
                                 facecolor=SURFACE)
        for ax in axes.flat:
            ax.set_facecolor(SURFACE)
        for ax, f in zip(axes.flat, page):
            _hist_panel(ax, X[f], y, f, bins, clip_quantiles)
        for ax in axes.flat[len(page):]:
            ax.axis("off")

        fig.legend(handles=[plt.Line2D([], [], color=PASS, lw=2, label="pass"),
                            plt.Line2D([], [], color=FAIL, lw=2, label="fail")],
                   loc="upper right", ncol=2, frameon=False, fontsize=8)
        rng = "full range" if clip_quantiles is None else \
            f"x-range {clip_quantiles[0]:.1%}-{clip_quantiles[1]:.1%} quantile"
        fig.suptitle(f"Feature distributions {page[0]}-{page[-1]}  (each class scaled to area 1, {rng})",
                     x=0.01, ha="left", fontsize=9, fontweight="bold", color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        yield fig


def save_feature_distributions_pdf(X, y, path, **kwargs):
    """Write all pages from plot_feature_distributions into one PDF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with PdfPages(path) as pdf:
        for fig in plot_feature_distributions(X, y, **kwargs):
            pdf.savefig(fig)
            plt.close(fig)
            n += 1
    return n
