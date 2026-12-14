"""Polynomial degree of the OLS model chosen by cross-validation on ALL the recordings.

Run from the project root:

    python -m src.poly_cv                       # all ETHAN grid sessions that have raw landmarks, degrees 1-5
    python -m src.poly_cv --name ETHAN --features v2 --max-degree 5

All sessions are stacked (frames, features, targets) and the polynomial OLS (`regression.OLS`, features
selected per axis as usual: X from lx, rx, yaw; Y from ry, pitch) is fitted on frames for degree 1..5.
Two cross-validations, each with the models fitted on ALL the training frames (no early-stopping holdout):

  A. Leave-one-session-out: train on every other session, test on the session left out (a NEW session).
  B. Grouped k-fold over screen positions: the stacked sessions are split by position (5 folds of 5
     positions, repeated with several random splits); the held-out positions are unseen in every session.

The score is the mean 2D error in px (also X and Y RMSE). The training error is shown too: a growing gap
to the CV error means overfitting.

Outputs: images/hyperparam_tune/deg/poly_degree_cv_<NAME>.png and results/model_eval/poly_degree_cv_<NAME>.txt
"""

import argparse
import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from src.regression import OLS
from src.training import find_files, load_recordings, compute_metrics, FEATURE_SETS

IMAGES_DIR = "images/hyperparam_tune/deg"
RESULTS_DIR = "results/model_eval"


def fit_and_score(features, targets, train, test, degree, ridge=1e-3, lasso=0.0):
    model = OLS(degree=degree, ridge=ridge, lasso=lasso).fit(features[train], targets[train])
    return (compute_metrics(model.predict(features[train]), targets[train]),
            compute_metrics(model.predict(features[test]), targets[test]),
            (len(model.coeffs_x), len(model.coeffs_y)))


def leave_one_session_out(features, targets, file_idxs, degrees):
    out = {d: [] for d in degrees}
    for degree in degrees:
        for session in np.unique(file_idxs):
            test = file_idxs == session
            out[degree].append(fit_and_score(features, targets, ~test, test, degree))
    return out


def grouped_position_folds(features, targets, point_idxs, degrees, n_folds, repeats, seed):
    out = {d: [] for d in degrees}
    positions = np.unique(point_idxs)
    for repeat in range(repeats):
        folds = np.array_split(np.random.default_rng(seed + repeat).permutation(positions), n_folds)
        for held_out in folds:
            test = np.isin(point_idxs, held_out)
            for degree in degrees:
                out[degree].append(fit_and_score(features, targets, ~test, test, degree))
    return out


def summarise(results, degrees, key):
    """mean, 95% CI half width (t) over folds, for the test and train value of `key`."""
    rows = {}
    for degree in degrees:
        test = np.array([r[1][key] for r in results[degree]])
        train = np.array([r[0][key] for r in results[degree]])
        half = stats.t.ppf(0.975, len(test) - 1) * test.std(ddof=1) / np.sqrt(len(test)) if len(test) > 1 else 0.0
        rows[degree] = {"cv": test.mean(), "half": half, "sd": test.std(ddof=1) if len(test) > 1 else 0.0,
                        "train": train.mean(), "n_params": results[degree][0][2]}
    return rows


def style(ax, ink, muted, grid, surface):
    ax.set_facecolor(surface)
    ax.grid(True, axis="y", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=muted)


def plot(schemes, degrees, save_path, title):
    cv_colour, x_colour, y_colour = "#2a78d6", "#1baf7a", "#eb6834"
    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    fig, axes = plt.subplots(2, len(schemes), figsize=(6.2 * len(schemes), 8.6), facecolor=surface, squeeze=False)
    for col, (name, subtitle, results, band) in enumerate(schemes):
        two_d = summarise(results, degrees, "mean_2d_px")
        rmse_x = summarise(results, degrees, "rmse_x_px")
        rmse_y = summarise(results, degrees, "rmse_y_px")
        cv = np.array([two_d[d]["cv"] for d in degrees])
        spread = np.array([two_d[d][band] for d in degrees])
        best = degrees[int(np.argmin(cv))]

        ax = axes[0, col]
        style(ax, ink, muted, grid, surface)
        if band == "half":
            # leave-one-session-out: show every held-out session (log axis, errors span orders of magnitude)
            for column, degree_values in enumerate(zip(*[[r[1]["mean_2d_px"] for r in results[d]] for d in degrees])):
                ax.plot(degrees, degree_values, color=cv_colour, lw=0.8, alpha=0.3, marker="o", ms=3,
                        label="each held-out session" if column == 0 else None)
            ax.plot(degrees, cv, color=cv_colour, lw=2.4, marker="o", ms=7, label="CV error (mean over sessions)")
            ax.set_yscale("log")
        else:
            ax.errorbar(degrees, cv, yerr=spread, color=cv_colour, lw=2.2, marker="o", ms=6, capsize=4, label="CV error")
        ax.plot(degrees, [two_d[d]["train"] for d in degrees], color=muted, lw=1.6, ls="--", marker="s", ms=4,
                label="training error")
        ax.scatter([best], [cv[best - degrees[0]]], s=150, facecolors="none", edgecolors=ink, lw=1.6, zorder=5)
        ax.annotate(f"best: degree {best}", (best, cv[best - degrees[0]]), xytext=(8, 14), textcoords="offset points",
                    fontsize=9.5, color=ink)
        ax.set_title(f"{name}\n{subtitle}", color=ink, fontsize=11.5, loc="left")
        ax.set_ylabel("Mean 2D error (px)", color=muted)
        ax.legend(frameon=False, labelcolor=ink, fontsize=9)

        ax = axes[1, col]
        style(ax, ink, muted, grid, surface)
        ax.plot(degrees, [rmse_x[d]["cv"] for d in degrees], color=x_colour, lw=2, marker="o", ms=5, label="X RMSE (CV)")
        ax.plot(degrees, [rmse_y[d]["cv"] for d in degrees], color=y_colour, lw=2, marker="o", ms=5, label="Y RMSE (CV)")
        if max(rmse_x[d]["cv"] for d in degrees) / min(rmse_x[d]["cv"] for d in degrees) > 8 or \
                max(rmse_y[d]["cv"] for d in degrees) / min(rmse_y[d]["cv"] for d in degrees) > 8:
            ax.set_yscale("log")
        ax.set_ylabel("RMSE (px)", color=muted)
        ax.set_xlabel("Polynomial degree", color=muted)
        ax.legend(frameon=False, labelcolor=ink, fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks(degrees)
    fig.suptitle(title, color=ink, fontsize=14, x=0.01, ha="left")
    fig.text(0.01, 0.005, "CV error: thin lines = each held-out session, log axis (left); error bars = +-1 sd over folds (right). "
             "Circled point = lowest mean CV error.", fontsize=8.5, color=muted)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def report(schemes, degrees):
    lines = []
    for name, subtitle, results, band in schemes:
        two_d, rmse_x, rmse_y = (summarise(results, degrees, k) for k in ("mean_2d_px", "rmse_x_px", "rmse_y_px"))
        lines += [f"{name}  ({subtitle})",
                  f"{'degree':>6}  {'params X/Y':>10}  {'CV 2D px':>10}  {'+-95% CI':>9}  {'+-1 sd':>8}  {'train 2D':>9}  "
                  f"{'CV X RMSE':>10}  {'CV Y RMSE':>10}"]
        for d in degrees:
            lines.append(f"{d:>6}  {str(two_d[d]['n_params']):>10}  {two_d[d]['cv']:>10.1f}  {two_d[d]['half']:>9.1f}  "
                         f"{two_d[d]['sd']:>8.1f}  {two_d[d]['train']:>9.1f}  {rmse_x[d]['cv']:>10.1f}  {rmse_y[d]['cv']:>10.1f}")
        best = min(degrees, key=lambda d: two_d[d]["cv"])
        lines += [f"  lowest CV 2D error: degree {best} ({two_d[best]['cv']:.1f} px); degree 1: {two_d[degrees[0]]['cv']:.1f} px", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Choose the polynomial degree of the OLS by cross-validation.")
    parser.add_argument("--name", default="ETHAN")
    parser.add_argument("--files", nargs="+", default=None, help="sessions to use (default: all with raw landmarks)")
    parser.add_argument("--features", default="v2", choices=list(FEATURE_SETS))
    parser.add_argument("--max-degree", type=int, default=5)
    parser.add_argument("--folds", type=int, default=5, help="position folds (default 5)")
    parser.add_argument("--repeats", type=int, default=5, help="random position splits (default 5)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    warnings.simplefilter("ignore")   # high degrees: numpy conditioning warnings

    label, paths = find_files(args.name, only_files=args.files)
    usable = [p for p in paths if "raw_landmarks" in np.load(p).files]
    skipped = [os.path.basename(p) for p in paths if p not in usable]
    if skipped:
        print(f"Skipping recordings without raw landmarks (feature set {args.features} needs them): {skipped}")
    features, point_idxs, file_idxs, targets = load_recordings(usable, args.features)
    names = [os.path.splitext(os.path.basename(p))[0] for p in usable]
    print(f"Stacked {len(features)} frames from {names} ({len(np.unique(point_idxs))} positions)")

    degrees = list(range(1, args.max_degree + 1))
    schemes = [
        ("A. Leave-one-session-out", f"train on {len(names) - 1} sessions, test on the session left out",
         leave_one_session_out(features, targets, file_idxs, degrees), "half"),
        ("B. Grouped k-fold over positions",
         f"stacked sessions, {args.folds} folds of positions x {args.repeats} random splits",
         grouped_position_folds(features, targets, point_idxs, degrees, args.folds, args.repeats, args.seed), "sd"),
    ]
    text = f"Polynomial OLS degree CV - {label} ({args.features}), sessions {names}\n\n" + report(schemes, degrees)
    print("\n" + text)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"poly_degree_cv_{label}.txt"), "w", encoding="utf-8") as file:
        file.write(text + "\n")
    image_path = os.path.join(IMAGES_DIR, f"poly_degree_cv_{label}.png")
    plot(schemes, degrees, image_path, f"OLS polynomial degree vs cross-validation error - {label} ({len(names)} sessions, all frames)")
    print(f"Saved {image_path}")


if __name__ == "__main__":
    main()
