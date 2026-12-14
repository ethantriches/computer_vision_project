"""Heat maps of the cross-validation error over polynomial degree x regularisation constant of the OLS.

Run from the project root:

    python -m src.hyperparam_tune                      # ridge (L2), all ETHAN sessions with raw landmarks, v2
    python -m src.hyperparam_tune --penalty lasso      # lasso (L1)

For every (constant, degree) cell the polynomial OLS (`regression.OLS(degree, ridge=...)` or `lasso=...`) is cross-validated
on ALL the stacked frames, fitted on all the training frames of each fold:

  - session CV  : leave-one-session-out (the test is a NEW session);
  - position CV : grouped k-fold over screen positions, stacked sessions (the test is NEW positions of known sessions).

The colour is the mean 2D error in px (darker = worse), on a log colour scale because the error of
high-degree, weakly regularised fits explodes. `ridge` is the Tikhonov penalty on the standardised polynomial
design matrix (intercept not penalised); the Gram matrix diagonal is about the number of training frames
(~7000), so values around 1e2 - 1e4 are where the penalty starts to matter. `lasso` is the sklearn Lasso alpha
(objective 1/(2n) |y - Xw|^2 + alpha |w|_1, targets in px): about 250 px of covariance between a feature and
the target already survives, so alphas of 1e2 - 1e3 remove most terms.

Outputs: images/hyperparam_tune/<penalty>/heatmap_<penalty>_degree_{session,position}_cv_<NAME>.png
         results/model_eval/hyperparam_<penalty>_degree_<NAME>.txt
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LogNorm

from src.regression import OLS
from src.training import find_files, load_recordings, FEATURE_SETS
from src.poly_cv import fit_and_score

IMAGES_DIR = "images/hyperparam_tune"          # + "/ridge" or "/lasso"
RESULTS_DIR = "results/model_eval"
RIDGE_VALUES = (0.0, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5)
LASSO_VALUES = (0.0, 1e-2, 1e-1, 1.0, 3.0, 1e1, 3e1, 1e2, 3e2, 1e3)
VALUES = {"ridge": RIDGE_VALUES, "lasso": LASSO_VALUES}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def ridge_label(value):
    return "0" if value == 0 else f"{value:g}"


def cv_grids(features, targets, point_idxs, file_idxs, degrees, ridges, n_folds, repeats, seed, penalty="ridge"):
    """DataFrames (constant x degree) of the mean 2D CV error for the two cross-validation schemes."""
    options = lambda value: ({"ridge": value} if penalty == "ridge" else {"ridge": 0.0, "lasso": value})
    sessions = np.unique(file_idxs)
    positions = np.unique(point_idxs)
    position_folds = []
    for repeat in range(repeats):
        position_folds += np.array_split(np.random.default_rng(seed + repeat).permutation(positions), n_folds)

    grids = {name: pd.DataFrame(index=[ridge_label(r) for r in ridges], columns=degrees, dtype=float)
             for name in ("session", "position")}
    for ridge in ridges:
        for degree in degrees:
            scores = [fit_and_score(features, targets, file_idxs != s, file_idxs == s, degree,
                                    **options(ridge))[1]["mean_2d_px"] for s in sessions]
            grids["session"].loc[ridge_label(ridge), degree] = np.mean(scores)
            scores = []
            for held_out in position_folds:
                test = np.isin(point_idxs, held_out)
                scores.append(fit_and_score(features, targets, ~test, test, degree,
                                            **options(ridge))[1]["mean_2d_px"])
            grids["position"].loc[ridge_label(ridge), degree] = np.mean(scores)
        print(f"  {penalty} {ridge_label(ridge):>6} done", flush=True)
    return grids


def heatmap(grid, title, subtitle, save_path, penalty="ridge"):
    values = grid.to_numpy(dtype=float)
    best_row, best_col = np.unravel_index(np.nanargmin(values), values.shape)
    cmap = sns.light_palette("#2a78d6", as_cmap=True)          # single-hue sequential: light = low error

    fig, ax = plt.subplots(figsize=(8.6, 6.6), facecolor=SURFACE)
    sns.heatmap(grid, ax=ax, cmap=cmap, norm=LogNorm(vmin=np.nanmin(values), vmax=np.nanmax(values)),
                annot=True, fmt=".0f", annot_kws={"fontsize": 9}, linewidths=1.2, linecolor=SURFACE,
                cbar_kws={"label": "Mean 2D error (px), log scale", "shrink": 0.85})
    ax.invert_yaxis()                                           # larger regularisation upwards
    ax.add_patch(plt.Rectangle((best_col, best_row), 1, 1, fill=False, edgecolor=INK, lw=2.6, clip_on=False))
    colourbar = ax.collections[0].colorbar                      # plain numbers instead of 10^n tick labels
    for set_formatter in (colourbar.ax.yaxis.set_major_formatter, colourbar.ax.yaxis.set_minor_formatter):
        set_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_xlabel("Polynomial degree", color=MUTED)
    ax.set_ylabel("Regularisation constant (ridge penalty)" if penalty == "ridge"
                  else "Regularisation constant (lasso alpha)", color=MUTED)
    ax.tick_params(colors=MUTED, rotation=0)
    ax.set_title(f"{title}\n{subtitle}", color=INK, fontsize=12, loc="left")
    fig.text(0.01, 0.01, f"Outlined cell = lowest error: degree {grid.columns[best_col]}, {penalty} {grid.index[best_row]}, "
             f"{values[best_row, best_col]:.1f} px.", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return grid.columns[best_col], grid.index[best_row], values[best_row, best_col]


def main():
    parser = argparse.ArgumentParser(description="Heat maps of CV error: polynomial degree x ridge constant.")
    parser.add_argument("--name", default="ETHAN")
    parser.add_argument("--penalty", default="ridge", choices=list(VALUES), help="ridge (L2, default) or lasso (L1)")
    parser.add_argument("--files", nargs="+", default=None)
    parser.add_argument("--features", default="v2", choices=list(FEATURE_SETS))
    parser.add_argument("--max-degree", type=int, default=5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3, help="random position splits (default 3)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    warnings.simplefilter("ignore")

    label, paths = find_files(args.name, only_files=args.files)
    usable = [p for p in paths if "raw_landmarks" in np.load(p).files]
    names = [os.path.splitext(os.path.basename(p))[0] for p in usable]
    features, point_idxs, file_idxs, targets = load_recordings(usable, args.features)
    degrees = list(range(1, args.max_degree + 1))
    values = VALUES[args.penalty]
    print(f"Stacked {len(features)} frames from {names}; {len(values)} {args.penalty} values x {len(degrees)} degrees")

    grids = cv_grids(features, targets, point_idxs, file_idxs, degrees, values, args.folds, args.repeats, args.seed,
                     args.penalty)

    lines = [f"CV error (mean 2D px) over polynomial degree x {args.penalty} - {label} ({args.features}), sessions {names}", ""]
    for key, title, subtitle in (
            ("session", "Session CV: leave-one-session-out", f"train on {len(names) - 1} sessions, test on a new session"),
            ("position", "Position CV: grouped k-fold over screen positions",
             f"{len(names)} sessions stacked, {args.folds} folds x {args.repeats} random splits, test on new positions")):
        path = os.path.join(IMAGES_DIR, args.penalty, f"heatmap_{args.penalty}_degree_{key}_cv_{label}.png")
        degree, constant, value = heatmap(grids[key], title, subtitle, path, args.penalty)
        print(f"Saved {path}   (best: degree {degree}, {args.penalty} {constant}, {value:.1f} px)")
        reference = grids[key].loc["0.001" if args.penalty == "ridge" else "0", 1]
        lines += [f"{title}  ({subtitle})", grids[key].round(1).to_string(),
                  f"  lowest: degree {degree}, {args.penalty} {constant}, {value:.1f} px; degree 1 with "
                  f"{'the default ridge 1e-3' if args.penalty == 'ridge' else 'no penalty'}: {reference:.1f} px", ""]
        if args.penalty == "lasso":   # how many terms survive at the best cell (fitted on all the data)
            model = OLS(degree=int(degree), ridge=0.0, lasso=float(constant)).fit(features, targets)
            lines.insert(-1, f"  at that cell, fitted on all the data: {np.count_nonzero(model.coeffs_x[1:])} of "
                             f"{len(model.coeffs_x) - 1} X terms and {np.count_nonzero(model.coeffs_y[1:])} of "
                             f"{len(model.coeffs_y) - 1} Y terms are nonzero")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"hyperparam_{args.penalty}_degree_{label}.txt"), "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
