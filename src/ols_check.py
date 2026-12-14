"""Overfitting check of the OLS model (focus: the Y axis).

Run from the project root, for example on the recordings that have raw landmarks:

    python -m src.ols_check --name ETHAN --files ETHAN_0.npz ETHAN_0_y.npz --features v2

What it checks, over many random splits BY STIMULUS (whole screen positions held out, all their frames):
1. Train vs test: error and R^2 on the frames the model was fitted on against the held-out stimuli.
   Overfitting shows up as a test error much larger than the train error.
2. Learning curve: Y error against the number of training positions. A model that does not overfit has
   train and test error converging as positions are added, with the test error already flat.
3. Regularisation sweep: if a stronger ridge penalty does not lower the test error, there is no variance
   to remove.
4. Parameters and coefficient stability across splits.
5. What the built-in regularisation (ridge, default 1e-3) actually does.

The report is saved to results/model_eval/ols_overfit_check_<NAME>.txt and a figure next to it.
"""

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.regression import OLS
from src.training import find_files, load_recordings, compute_metrics, is_only_y_file, OLS_DEGREE, FEATURE_SETS
from src.model_eval import split_by_stimulus

RESULTS_DIR = "results/model_eval"
RIDGE_VALUES = (0.0, 1e-3, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def metrics_of(model, features, targets):
    return compute_metrics(model.predict(features), targets)


def train_vs_test(features, targets, splits, ridge):
    rows = []
    for test, train, _ in splits:
        model = OLS(degree=OLS_DEGREE, ridge=ridge).fit(features[train], targets[train])
        rows.append((metrics_of(model, features[train], targets[train]),
                     metrics_of(model, features[test], targets[test]), model))
    return rows


def learning_curve(features, targets, point_idxs, splits, sizes, repeats, seed):
    """Y RMSE (px) on the training positions used and on the test stimuli, per number of positions."""
    rng = np.random.default_rng(seed)
    curve = {n: {"train": [], "test": []} for n in sizes}
    for test, train, _ in splits:
        positions = np.unique(point_idxs[train])
        for n in sizes:
            for _ in range(repeats if n < len(positions) else 1):
                chosen = positions if n >= len(positions) else rng.choice(positions, n, replace=False)
                rows = train & np.isin(point_idxs, chosen)
                model = OLS(degree=OLS_DEGREE).fit(features[rows], targets[rows])
                curve[n]["train"].append(metrics_of(model, features[rows], targets[rows])["rmse_y_px"])
                curve[n]["test"].append(metrics_of(model, features[test], targets[test])["rmse_y_px"])
    return curve


def plot_curve(curve, save_path, title):
    train_colour, test_colour = "#2a78d6", "#eb6834"
    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    sizes = sorted(curve)
    fig, ax = plt.subplots(figsize=(7, 4.6), facecolor=surface)
    ax.set_facecolor(surface)
    for key, colour, label in (("train", train_colour, "train (positions used for fitting)"),
                               ("test", test_colour, "test (held-out stimuli)")):
        mean = np.array([np.mean(curve[n][key]) for n in sizes])
        sd = np.array([np.std(curve[n][key]) for n in sizes])
        ax.plot(sizes, mean, color=colour, lw=2, marker="o", ms=5, label=label)
        ax.fill_between(sizes, mean - sd, mean + sd, color=colour, alpha=0.15, lw=0)
    ax.set_xlabel("Number of training screen positions", color=muted)
    ax.set_ylabel("Y error, RMSE (px)", color=muted)
    ax.set_title(title, color=ink, fontsize=12, loc="left")
    ax.grid(True, color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=muted)
    ax.legend(frameon=False, labelcolor=ink)
    fig.text(0.01, 0.01, "Mean and +-1 sd over splits and random subsets of the training positions.",
             fontsize=8.5, color=muted)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Overfitting check of the OLS model.")
    parser.add_argument("--name", default="ETHAN")
    parser.add_argument("--files", nargs="+", default=None, help="use only these files")
    parser.add_argument("--features", default="stored", choices=["stored", *FEATURE_SETS])
    parser.add_argument("--n-splits", type=int, default=30, help="random stimulus splits (default 30)")
    parser.add_argument("--test-points", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3, help="random position subsets per size (learning curve)")
    args = parser.parse_args()

    label, paths = find_files(args.name, only_files=args.files)
    features, point_idxs, file_idxs, targets = load_recordings(paths, args.features)
    supplement = np.array([is_only_y_file(p) for p in paths])[file_idxs]
    splits = [split_by_stimulus(point_idxs, args.test_points, args.seed + k, ~supplement)
              for k in range(args.n_splits)]
    n_train_positions = len(np.unique(point_idxs[splits[0][1]]))

    lines = [f"OLS overfitting check - {label}", "",
             f"recordings: {[os.path.basename(p) for p in paths]}   feature set: {args.features}",
             f"{len(features)} frames, {len(splits)} random splits by stimulus, {args.test_points} test stimuli each, "
             f"about {n_train_positions} training positions (including the only-Y positions)", ""]

    # 1. train vs test
    rows = train_vs_test(features, targets, splits, ridge=1e-3)
    lines.append("1. Train vs test (OLS as used: ridge 1e-3, degree %d). Mean over splits; 'worse' = test worse than train" % OLS_DEGREE)
    lines.append(f"{'metric':>12}  {'train':>9}  {'test':>9}  {'test-train':>10}  {'test worse in':>14}")
    for key, label_text, lower_is_better in (("rmse_y_px", "Y RMSE px", True), ("mae_y_px", "Y MAE px", True),
                                              ("mean_2d_px", "2D px", True), ("rmse_x_px", "X RMSE px", True),
                                              ("r2_y", "R2 y", False), ("r2_x", "R2 x", False)):
        train = np.array([r[0][key] for r in rows])
        test = np.array([r[1][key] for r in rows])
        worse = (test > train) if lower_is_better else (test < train)
        lines.append(f"{label_text:>12}  {train.mean():>9.3f}  {test.mean():>9.3f}  {test.mean() - train.mean():>+10.3f}  "
                     f"{int(worse.sum()):>9}/{len(rows)}")
    ratio = np.array([r[1]["rmse_y_px"] / r[0]["rmse_y_px"] for r in rows])
    lines.append(f"Y RMSE test/train ratio: mean {ratio.mean():.2f}, min {ratio.min():.2f}, max {ratio.max():.2f} "
                 "(1 = no gap; a clearly overfitted model has a large ratio in every split)")
    lines.append("")

    # 2. learning curve
    sizes = [n for n in (3, 5, 8, 11, 14, 17, 20) if n < n_train_positions] + [n_train_positions]
    curve = learning_curve(features, targets, point_idxs, splits, sizes, args.repeats, args.seed)
    lines.append("2. Learning curve: Y RMSE (px) against the number of training positions (mean over splits and subsets)")
    lines.append(f"{'positions':>10}  {'train':>8}  {'test':>8}  {'gap':>8}")
    for n in sizes:
        tr, te = np.mean(curve[n]["train"]), np.mean(curve[n]["test"])
        lines.append(f"{n:>10}  {tr:>8.1f}  {te:>8.1f}  {te - tr:>+8.1f}")
    lines.append("")

    # 3. ridge sweep
    lines.append("3. Does more regularisation help? (ridge penalty on the standardised design matrix; the Gram")
    lines.append(f"   matrix diagonal is about the number of fitted frames, here ~{int(np.mean([(~s[0]).sum() for s in splits]))})")
    lines.append(f"{'ridge':>9}  {'test Y RMSE px':>15}  {'test R2 y':>10}  {'test 2D px':>11}")
    for ridge in RIDGE_VALUES:
        sweep = train_vs_test(features, targets, splits, ridge)
        lines.append(f"{ridge:>9g}  {np.mean([r[1]['rmse_y_px'] for r in sweep]):>15.2f}  "
                     f"{np.mean([r[1]['r2_y'] for r in sweep]):>10.3f}  {np.mean([r[1]['mean_2d_px'] for r in sweep]):>11.2f}")
    lines.append("")

    # 4. parameters and stability
    coefs = np.array([r[2].coeffs_y for r in rows])
    gains = np.array([r[2].gain_y for r in rows])
    n_params_y = coefs.shape[1] + gains.shape[1]
    lines.append(f"4. Parameters of the Y model: {coefs.shape[1]} coefficients (intercept + ry + pitch, standardised) + "
                 f"2 gain terms = {n_params_y}, fitted on about {int(np.mean([s[1].sum() for s in splits]))} frames from "
                 f"{n_train_positions} positions.")
    lines.append(f"   coefficients over splits: mean {np.round(coefs.mean(0), 1).tolist()}, sd {np.round(coefs.std(0), 1).tolist()}"
                 f"   gain slope {gains[:, 0].mean():.4f} (sd {gains[:, 0].std():.4f}), intercept {gains[:, 1].mean():.1f} px")
    lines.append("")

    # 5. what the built-in regularisation does
    train_all = ~supplement | supplement
    plain = OLS(degree=OLS_DEGREE, ridge=0.0).fit(features[train_all], targets[train_all])
    built_in = OLS(degree=OLS_DEGREE, ridge=1e-3).fit(features[train_all], targets[train_all])
    lines.append("5. Built-in regularisation: Ridge (L2 penalty, intercept not penalised), default 1e-3. Not Lasso (no L1).")
    lines.append(f"   max |Y coefficient difference| ridge 1e-3 vs no penalty: {np.abs(plain.coeffs_y - built_in.coeffs_y).max():.2e} "
                 f"(coefficients are of size {np.abs(plain.coeffs_y).max():.0f})")
    lines.append(f"   max |prediction difference|: {np.abs(plain.predict(features) - built_in.predict(features)).max():.4f} px")

    report = "\n".join(lines)
    print(report)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"ols_overfit_check_{label}.txt")
    with open(out_path, "w", encoding="utf-8") as file:
        file.write(report + "\n")
    plot_curve(curve, os.path.join(RESULTS_DIR, f"ols_learning_curve_{label}.png"),
               f"OLS learning curve, Y axis - {label} ({args.features})")
    print(f"\nSaved report and figure to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
