"""Fast model evaluation without the GUI: train/test split, multi-seed comparison, scatter maps.

Run from the project root:

    python -m src.model_eval                       # ETHAN's recordings, 6 MLP seeds
    python -m src.model_eval --name ANNA           # another person
    python -m src.model_eval --n-seeds 1           # single quick run
    python -m src.model_eval --test-points 8 --seed 3 --w-decay

The split is by STIMULUS: a few calibration points are held out for testing and
ALL their frames (in every session) go to the test set. Frames of one point are
near-duplicates, so a random frame split would leak.

Fair comparison: both models are fitted on exactly the same frames and scored on
exactly the same test frames. The MLP's early stopping holds some of the training
points out of the weight updates; OLS is fitted without those points too.

Winner's curse: one MLP run depends on its random initialisation, so picking the
best run (or judging a single run) overstates the model. The train and test data
are therefore kept fixed and the MLP is refitted with `--n-seeds` different seeds
(default 6). OLS is deterministic, so it is fitted once. The models are compared
on the AVERAGE over seeds, with the per-seed spread and a paired confidence
interval on the difference.

Several splits: the 6-seed test is repeated on `--n-splits` different stimulus splits
(default 5; split seeds `--seed`, `--seed`+1, ...). By Adam's law (law of total
expectation, E[X] = E[E[X | split]]) a model's score is the average over splits of its
per-split average over seeds. The paired MLP - OLS difference is taken per split, so its
confidence interval reflects how much the result changes from split to split. By the law
of total variance the spread of an MLP score is split into a within-split (seed) part and
a between-split part; both are reported.

Outputs:
    results/model_eval/seed_split_test_<NAME>.csv / _summary.txt / .png   all splits (Adam's law)
    results/model_eval/seed_test_<NAME>.csv        every metric of every seed (first split)
    results/model_eval/seed_test_<NAME>_summary.txt  settings, averages, paired comparison
    results/model_eval/seed_test_<NAME>.png        per-seed test metrics vs OLS
    images/model_eval/calibration_scatter_<NAME>.png   2 x 1 grid (OLS above MLP): blue = test stimuli, red = model
                                                   output for every frame (MLP: first seed)
    images/data_shapes/data_shape_<NAME>.png       pair-plot matrix (skip with --no-pairs)
The models are not saved; use `src.training` for that.
"""

import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from src import plots
from src.regression import OLS
from src.NeuralNetwork import MLPRegressor
from src.data_shapes import plot_pair_matrix
from src.training import (
    find_files, load_recordings, compute_metrics, stimulus_level_error, is_only_y_file,
    FEATURE_SETS,
    OLS_DEGREE, W_DECAY, W_DECAY_VALUE,
)

OUTPUT_DIR = "images/model_eval"
RESULTS_DIR = "results/model_eval"
DATA_SHAPES_DIR = "images/data_shapes"
N_SEEDS = 6
N_SPLITS = 5
METRICS = ("r2_x", "r2_y", "mean_2d_px", "stim_2d_px")
METRIC_LABELS = {"r2_x": "R2 x", "r2_y": "R2 y", "mean_2d_px": "mean 2D px", "stim_2d_px": "stim 2D px"}


def split_by_stimulus(point_idxs, n_test_points, seed, candidate_rows=None):
    """Pick random test stimuli among the `candidate_rows` frames (all frames by default).

    Returns (test mask, train mask, 1-based test point ids). The test frames are the candidate frames at
    the chosen positions; the training frames are ALL frames not at those positions, so a supplementary
    recording at a test position can never leak into training. The choice depends only on the candidate
    positions, so it is identical with and without the supplement.
    """
    if candidate_rows is None:
        candidate_rows = np.ones(len(point_idxs), dtype=bool)
    points = np.unique(point_idxs[candidate_rows])
    n_test_points = max(1, min(n_test_points, len(points) - 3))
    test_points = np.random.default_rng(seed).choice(points, n_test_points, replace=False)
    at_test_points = np.isin(point_idxs, test_points)
    return at_test_points & candidate_rows, ~at_test_points, sorted(int(p) + 1 for p in test_points)


def score(model, rows):
    """Metrics of one model on every row set: {set_name: {metric: value, "frames": n}}."""
    scores = {}
    for set_name, (features, targets, file_idxs, point_idxs) in rows.items():
        pred = model.predict(features)
        m = compute_metrics(pred, targets)
        scores[set_name] = {
            "frames": len(features), "r2_x": m["r2_x"], "r2_y": m["r2_y"], "mean_2d_px": m["mean_2d_px"],
            "stim_2d_px": stimulus_level_error(pred, targets, file_idxs, point_idxs),
        }
    return scores


def build_summary(label, settings, ols_score, mlp_scores, seeds):
    """Text report: averages over seeds and the paired MLP - OLS comparison (test set)."""
    n_seeds = len(seeds)
    lines = [f"Seed test - {label}", ""]
    lines += [f"{key}: {value}" for key, value in settings.items()]
    lines.append("")

    ols_test = ols_score["test"]
    mlp_test = {m: np.array([s["test"][m] for s in mlp_scores]) for m in METRICS}
    lines.append(f"Test set, MLP over {n_seeds} seed(s) {seeds} vs OLS (deterministic, fitted once)")
    lines.append(f"{'metric':>11}  {'OLS':>9}  {'MLP mean':>9}  {'MLP std':>8}  {'MLP min':>9}  {'MLP max':>9}")
    for metric in METRICS:
        values = mlp_test[metric]
        std = values.std(ddof=1) if n_seeds > 1 else float("nan")
        lines.append(f"{METRIC_LABELS[metric]:>11}  {ols_test[metric]:>9.3f}  {values.mean():>9.3f}  "
                     f"{std:>8.3f}  {values.min():>9.3f}  {values.max():>9.3f}")
    lines.append("")

    # Paired comparison: the data are identical for every seed, so MLP(seed) - OLS isolates the model.
    lines.append("Paired difference MLP - OLS on the test set (negative error / positive R2 favours the MLP):")
    for metric in METRICS:
        diffs = mlp_test[metric] - ols_test[metric]
        better = (diffs > 0) if metric.startswith("r2") else (diffs < 0)
        text = f"{METRIC_LABELS[metric]:>11}: mean {diffs.mean():+.3f}"
        if n_seeds > 1:
            half_width = stats.t.ppf(0.975, n_seeds - 1) * diffs.std(ddof=1) / np.sqrt(n_seeds)
            text += f"  95% CI [{diffs.mean() - half_width:+.3f}, {diffs.mean() + half_width:+.3f}]"
        text += f"  MLP better in {int(better.sum())}/{n_seeds} seeds"
        lines.append(text)
    lines += [
        "",
        "Reading: the CI covers initialisation variance only. The split is fixed and the test set is a few",
        "stimuli, so a CI that excludes 0 does not prove the MLP is better on new data. A CI that",
        "includes 0 means no clear winner on this split.",
    ]
    return "\n".join(lines)


def save_seed_csv(path, ols_score, mlp_scores, seeds):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "seed", "set", "frames", *METRICS])
        for set_name, values in ols_score.items():
            writer.writerow(["OLS", "", set_name, values["frames"], *[f"{values[m]:.6f}" for m in METRICS]])
        for seed, scores in zip(seeds, mlp_scores):
            for set_name, values in scores.items():
                writer.writerow(["MLP", seed, set_name, values["frames"], *[f"{values[m]:.6f}" for m in METRICS]])


def plot_seed_test(ols_score, mlp_scores, seeds, save_path, title):
    """Per-seed MLP test metrics (dots, mean bar) against the OLS value (dashed line)."""
    mlp_colour, ols_colour = "#2a78d6", "#eb6834"
    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    metrics = ("mean_2d_px", "stim_2d_px", "r2_x", "r2_y")

    fig, axes = plt.subplots(1, len(metrics), figsize=(3.3 * len(metrics), 4.2), facecolor=surface)
    for ax, metric in zip(axes, metrics):
        values = np.array([s["test"][metric] for s in mlp_scores])
        ax.set_facecolor(surface)
        ax.scatter(np.zeros(len(values)) + np.linspace(-0.12, 0.12, len(values)), values, s=46,
                   color=mlp_colour, zorder=3, label="MLP (one dot per seed)")
        ax.hlines(values.mean(), -0.3, 0.3, color=mlp_colour, lw=2.2, label="MLP mean over seeds")
        ax.hlines(ols_score["test"][metric], -0.3, 0.3, color=ols_colour, lw=2.2, ls="--", label="OLS")
        ax.set_xlim(-0.6, 0.6)
        ax.set_xticks([])
        ax.set_title(METRIC_LABELS[metric], color=ink, fontsize=12, loc="left")
        ax.grid(True, axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(grid)
        ax.tick_params(colors=muted)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", ncol=3, frameon=False, labelcolor=ink, fontsize=9)

    fig.suptitle(title, color=ink, fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.015, f"Same train and test data for all {len(seeds)} seeds; test-set metrics.",
             fontsize=9, color=muted)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved seed-test figure to {save_path}")


def run_split(features, targets, file_idxs, point_idxs, split_seed, n_test_points, seeds, weight_decay,
              supplement=None, fusion="input", pose_y=(0, 1, 2), linear_skip=False):
    """Fit OLS once and the MLP for every seed on one stimulus split; score both on the test frames.

    `supplement` marks the only-Y frames: training-only, never tested, never used for early stopping.
    """
    if supplement is None:
        supplement = np.zeros(len(targets), dtype=bool)
    test, train, test_points = split_by_stimulus(point_idxs, n_test_points, split_seed,
                                                 candidate_rows=~supplement)
    print(f"\nSplit {split_seed}: test points {test_points} ({test.sum()} frames), train on "
          f"{len(np.unique(point_idxs[train]))} other positions ({train.sum()} frames, "
          f"{(train & supplement).sum()} of them only-Y supplement).")
    test_rows = (features[test], targets[test], file_idxs[test], point_idxs[test])

    ols = fit_rows = rows = first_mlp = ols_score = None
    mlp_scores = []
    for seed in seeds:
        print(f"  Fitting MLP, seed {seed}...")
        mlp = MLPRegressor(weight_decay=weight_decay, seed=seed, fusion=fusion, pose_y=pose_y,
                           linear_skip=linear_skip).fit(
            features[train], targets[train], groups=point_idxs[train],
            val_pool=np.unique(point_idxs[train & ~supplement]))
        mlp_fit_rows = np.flatnonzero(train)[mlp.train_idxs]

        if fit_rows is None:
            # The MLP decides which training frames are really fitted (its early-stopping points are
            # left out); OLS is fitted on exactly those frames, once, and every seed reuses them.
            fit_rows, first_mlp = mlp_fit_rows, mlp
            ols = OLS(degree=OLS_DEGREE).fit(features[fit_rows], targets[fit_rows])
            rows = {"train": (features[fit_rows], targets[fit_rows], file_idxs[fit_rows], point_idxs[fit_rows]),
                    "test": test_rows}
            ols_score = score(ols, rows)
        elif not np.array_equal(mlp_fit_rows, fit_rows):
            raise RuntimeError("The training frames changed between seeds; the comparison would be unfair.")
        mlp_scores.append(score(mlp, rows))

    return {
        "split_seed": split_seed, "test": test, "test_points": test_points, "fit_rows": fit_rows,
        "stopping_points": sorted(int(p) + 1 for p in set(point_idxs[train]) - set(point_idxs[fit_rows])),
        "ols": ols, "first_mlp": first_mlp, "ols_score": ols_score, "mlp_scores": mlp_scores,
    }


def build_split_summary(label, settings, results, seeds):
    """Adam's law summary: per-split seed averages, averaged over splits, plus paired differences."""
    n_splits, n_seeds = len(results), len(seeds)
    ols = {m: np.array([r["ols_score"]["test"][m] for r in results]) for m in METRICS}                # (splits,)
    mlp = {m: np.array([[s["test"][m] for s in r["mlp_scores"]] for r in results]) for m in METRICS}  # (splits, seeds)
    mlp_split_mean = {m: mlp[m].mean(axis=1) for m in METRICS}                                        # E[score | split]

    lines = [f"Multi-split seed test - {label}", ""]
    lines += [f"{key}: {value}" for key, value in settings.items()]
    lines += ["", "Test set. Per split: OLS value and MLP average over seeds, E[score | split].",
              f"{'split':>5}  {'test points':<22}" + "".join(
                  f"  {METRIC_LABELS[m] + ' OLS':>16}  {METRIC_LABELS[m] + ' MLP':>16}"
                  for m in ("mean_2d_px", "r2_x", "r2_y"))]
    for k, result in enumerate(results):
        lines.append(f"{result['split_seed']:>5}  {str(result['test_points']):<22}" + "".join(
            f"  {ols[m][k]:>16.3f}  {mlp_split_mean[m][k]:>16.3f}" for m in ("mean_2d_px", "r2_x", "r2_y")))

    lines += ["", f"Adam's law: average over {n_splits} split(s) of the per-split average over {n_seeds} seed(s).",
              f"{'metric':>11}  {'OLS':>9}  {'OLS split sd':>12}  {'MLP':>9}  {'MLP split sd':>12}  {'MLP seed sd':>11}"]
    for m in METRICS:
        ols_sd = ols[m].std(ddof=1) if n_splits > 1 else float("nan")
        split_sd = mlp_split_mean[m].std(ddof=1) if n_splits > 1 else float("nan")
        seed_sd = np.sqrt(np.mean(mlp[m].var(axis=1, ddof=1))) if n_seeds > 1 else float("nan")
        lines.append(f"{METRIC_LABELS[m]:>11}  {ols[m].mean():>9.3f}  {ols_sd:>12.3f}  "
                     f"{mlp_split_mean[m].mean():>9.3f}  {split_sd:>12.3f}  {seed_sd:>11.3f}")
    lines.append("(split sd: spread of the per-split values between splits; seed sd: within-split spread over seeds,"
                 " pooled. Law of total variance: total variance = within-split + between-split.)")

    lines += ["", "Paired difference MLP - OLS per split (MLP seed-average minus OLS); negative error / positive R2 "
                  "favours the MLP:"]
    for m in METRICS:
        diffs = mlp_split_mean[m] - ols[m]
        better = (diffs > 0) if m.startswith("r2") else (diffs < 0)
        text = f"{METRIC_LABELS[m]:>11}: mean {diffs.mean():+.3f}"
        if n_splits > 1:
            half_width = stats.t.ppf(0.975, n_splits - 1) * diffs.std(ddof=1) / np.sqrt(n_splits)
            text += f"  95% CI [{diffs.mean() - half_width:+.3f}, {diffs.mean() + half_width:+.3f}]"
        text += f"  MLP better in {int(better.sum())}/{n_splits} splits"
        lines.append(text)
    lines += ["", "Reading: the unit of the CI is the split (each split's MLP score is already averaged over seeds),",
              "so it reflects both which stimuli are held out and the initialisation. With few splits the CI is wide;",
              "a CI that includes 0 means no clear winner."]
    return "\n".join(lines)


def save_split_csv(path, results, seeds):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split_seed", "test_points", "model", "seed", "set", "frames", *METRICS])
        for result in results:
            points = " ".join(str(p) for p in result["test_points"])
            for set_name, values in result["ols_score"].items():
                writer.writerow([result["split_seed"], points, "OLS", "", set_name, values["frames"],
                                 *[f"{values[m]:.6f}" for m in METRICS]])
            for seed, scores in zip(seeds, result["mlp_scores"]):
                for set_name, values in scores.items():
                    writer.writerow([result["split_seed"], points, "MLP", seed, set_name, values["frames"],
                                     *[f"{values[m]:.6f}" for m in METRICS]])


def plot_split_test(results, seeds, save_path, title):
    """Per split: MLP seeds (dots), MLP seed-average (bar), OLS (dash); last column = Adam's-law averages."""
    mlp_colour, ols_colour = "#2a78d6", "#eb6834"
    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    metrics = ("mean_2d_px", "stim_2d_px", "r2_x", "r2_y")
    n_splits = len(results)
    average_x = n_splits + 0.6

    fig, axes = plt.subplots(1, len(metrics), figsize=(4.0 * len(metrics), 4.6), facecolor=surface)
    for ax, metric in zip(axes, metrics):
        ols_values = np.array([r["ols_score"]["test"][metric] for r in results])
        mlp_values = np.array([[s["test"][metric] for s in r["mlp_scores"]] for r in results])
        ax.set_facecolor(surface)
        for k in range(n_splits):
            ax.scatter(k + np.linspace(-0.18, 0.18, mlp_values.shape[1]), mlp_values[k], s=22, color=mlp_colour,
                       alpha=0.45, zorder=3, label="MLP (one dot per seed)" if k == 0 else None)
            ax.hlines(mlp_values[k].mean(), k - 0.3, k + 0.3, color=mlp_colour, lw=2.2,
                      label="MLP seed average" if k == 0 else None)
            ax.hlines(ols_values[k], k - 0.3, k + 0.3, color=ols_colour, lw=2.2, ls="--",
                      label="OLS" if k == 0 else None)
        ax.axvline(n_splits - 0.2, color=grid, lw=1)
        ax.hlines(mlp_values.mean(axis=1).mean(), average_x - 0.3, average_x + 0.3, color=mlp_colour, lw=4,
                  label="Average over splits (Adam's law)")
        ax.hlines(ols_values.mean(), average_x - 0.3, average_x + 0.3, color=ols_colour, lw=4, ls="--")
        ax.set_xticks(list(range(n_splits)) + [average_x])
        ax.set_xticklabels([f"split {r['split_seed']}" for r in results] + ["average"], fontsize=8.5, rotation=30)
        ax.set_title(METRIC_LABELS[metric], color=ink, fontsize=12, loc="left")
        ax.grid(True, axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(grid)
        ax.tick_params(colors=muted, length=0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", ncol=4, frameon=False, labelcolor=ink, fontsize=9)
    fig.suptitle(title, color=ink, fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.015, f"{n_splits} splits x {len(seeds)} seeds; test-set metrics; same train/test data for "
             "both models within a split.", fontsize=9, color=muted)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved multi-split figure to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Fast train/test evaluation of the gaze models (no GUI).")
    parser.add_argument("--name", default="ETHAN", help="whose recordings to use (default ETHAN)")
    parser.add_argument("--test-points", type=int, default=5, help="stimuli held out for testing (default 5)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the first random stimulus split")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS,
                        help=f"different splits to repeat the test on (default {N_SPLITS})")
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS, help=f"MLP seeds per split (default {N_SEEDS})")
    parser.add_argument("--mlp-seed", type=int, default=0, help="first MLP seed; the others follow it")
    parser.add_argument("--w-decay", action="store_true", help="MLP weight decay on (same as W_DECAY = True)")
    parser.add_argument("--w-decay-value", type=float, default=W_DECAY_VALUE)
    parser.add_argument("--no-pairs", action="store_true", help="skip the data-shape pair-plot matrix")
    parser.add_argument("--files", nargs="+", default=None,
                        help="use only these files, e.g. --files ETHAN_0.npz ETHAN_0_y.npz")
    parser.add_argument("--features", default="stored", choices=["stored", *FEATURE_SETS],
                        help="feature set: 'stored' (as recorded) or v1/v2/v3 recomputed from raw landmarks "
                             "(needs recordings with format_version 2)")
    parser.add_argument("--mlp-fusion", default="input", choices=["input", "output"],
                        help="MLP: average the two eyes before the network (input, default) or average the "
                             "per-eye predictions after it (output)")
    parser.add_argument("--mlp-y-pose", default="all", choices=list(MLPRegressor.POSE_CHOICES),
                        help="head-pose inputs of the MLP's Y network: all (yaw, pitch, roll), pitch, or none")
    parser.add_argument("--mlp-skip", action="store_true",
                        help="MLP: add a direct linear input->output path next to the hidden layer")
    parser.add_argument("--run-tag", default="",
                        help="text appended to every output name (e.g. new, old) so runs do not overwrite each other")
    parser.add_argument("--y-supplement", action="store_true",
                        help="also use the only-Y recordings (*_y.npz) as a training-only supplement (the test "
                             "stimuli stay the same); by default they are left out")
    args = parser.parse_args()

    label, paths = find_files(args.name, include_only_y=args.y_supplement, only_files=args.files)
    features, point_idxs, file_idxs, targets = load_recordings(paths, args.features)
    print(f"Loaded {len(features)} frames from {len(paths)} file(s): {[os.path.basename(p) for p in paths]}")
    supplement = np.array([is_only_y_file(p) for p in paths])[file_idxs]   # frames of only-Y files
    if supplement.any():
        print(f"Only-Y supplement: {supplement.sum()} frames (training only).")

    weight_decay = args.w_decay_value if (W_DECAY or args.w_decay) else 0.0
    print(f"MLP weight decay: {weight_decay if weight_decay > 0 else 'off'}")

    seeds = [args.mlp_seed + k for k in range(max(1, args.n_seeds))]
    results = [run_split(features, targets, file_idxs, point_idxs, args.seed + k, args.test_points, seeds,
                         weight_decay, supplement, args.mlp_fusion,
                         MLPRegressor.POSE_CHOICES[args.mlp_y_pose], args.mlp_skip)
               for k in range(max(1, args.n_splits))]
    weight_decay_text = weight_decay if weight_decay > 0 else "off"
    # keeps weight-decay and Y-supplement results apart from the baseline files
    tag = (f"_wd{weight_decay:g}" if weight_decay > 0 else "") + ("_ysup" if supplement.any() else "") + (
        f"_f{args.features}" if args.features != "stored" else "") + (
        "_fo" if args.mlp_fusion == "output" else "") + (
        f"_yp{args.mlp_y_pose}" if args.mlp_y_pose != "all" else "") + (
        "_sk" if args.mlp_skip else "") + (f"_{args.run_tag}" if args.run_tag else "")
    recordings = [os.path.basename(p) for p in paths]
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # First split: the original single-split seed test (same files as before).
    first = results[0]
    first_settings = {
        "recordings": recordings,
        "test points (1-based)": first["test_points"],
        "split seed": first["split_seed"],
        "frames fitted by both models": f"{len(first['fit_rows'])} from "
                                        f"{len(np.unique(point_idxs[first['fit_rows']]))} points",
        "points used only for MLP early stopping": first["stopping_points"],
        "test frames": int(first["test"].sum()),
        "only-Y supplement frames (training only)": int(supplement.sum()),
        "feature set": args.features, "MLP eye fusion": args.mlp_fusion,
        "MLP Y-network head pose": args.mlp_y_pose, "MLP linear skip": args.mlp_skip,
        "MLP seeds": seeds, "MLP weight decay": weight_decay_text, "OLS degree": OLS_DEGREE,
    }
    summary = build_summary(label, first_settings, first["ols_score"], first["mlp_scores"], seeds)
    print("\n" + summary + "\n")
    save_seed_csv(os.path.join(RESULTS_DIR, f"seed_test_{label}{tag}.csv"), first["ols_score"], first["mlp_scores"], seeds)
    with open(os.path.join(RESULTS_DIR, f"seed_test_{label}{tag}_summary.txt"), "w", encoding="utf-8") as file:
        file.write(summary + "\n")
    plot_seed_test(first["ols_score"], first["mlp_scores"], seeds,
                   os.path.join(RESULTS_DIR, f"seed_test_{label}{tag}.png"),
                   title=f"MLP over {len(seeds)} seeds vs OLS - {label} (split {first['split_seed']})")

    if len(results) > 1:
        split_settings = {
            "recordings": recordings, "split seeds": [r["split_seed"] for r in results],
            "test stimuli per split": args.test_points,
            "only-Y supplement frames (training only)": int(supplement.sum()),
            "feature set": args.features, "MLP eye fusion": args.mlp_fusion,
            "MLP Y-network head pose": args.mlp_y_pose, "MLP linear skip": args.mlp_skip, "MLP seeds": seeds,
            "MLP weight decay": weight_decay_text, "OLS degree": OLS_DEGREE,
        }
        split_summary = build_split_summary(label, split_settings, results, seeds)
        print("\n" + split_summary + "\n")
        save_split_csv(os.path.join(RESULTS_DIR, f"seed_split_test_{label}{tag}.csv"), results, seeds)
        with open(os.path.join(RESULTS_DIR, f"seed_split_test_{label}{tag}_summary.txt"), "w", encoding="utf-8") as file:
            file.write(split_summary + "\n")
        plot_split_test(results, seeds, os.path.join(RESULTS_DIR, f"seed_split_test_{label}{tag}.png"),
                        title=f"{len(results)} splits x {len(seeds)} seeds, MLP vs OLS - {label}")
    print(f"Saved results to {RESULTS_DIR}/")

    test = first["test"]
    test_targets = targets[test]
    stimulus_positions = np.unique(test_targets, axis=0)
    panels = []
    for model_name, model in (("OLS", first["ols"]), ("MLP", first["first_mlp"])):
        pred = model.predict(features[test])
        mean_error = np.hypot(*(pred - test_targets).T).mean()
        seed_note = f", seed {seeds[0]}" + (f", weight decay {weight_decay:g}" if weight_decay > 0 else "") \
            if model_name == "MLP" else ""
        panels.append((f"{model_name}{seed_note} - mean 2D error {mean_error:.0f} px",
                       np.column_stack([pred, test_targets])))
    plots.plot_gaze_scatter_panels(
        panels, stimulus_positions,
        save_path=os.path.join(OUTPUT_DIR, f"calibration_scatter_{label}{tag}.png"),
        title=f"Held-out stimuli ({len(stimulus_positions)} stimuli, {test.sum()} frames, "
              f"split {first['split_seed']}) - {label}",
        show=False,
    )

    if not args.no_pairs:
        plot_pair_matrix(features, targets, os.path.join(DATA_SHAPES_DIR, f"data_shape_{label}.png"),
                         title=f"Data shape - {label} ({len(features)} frames)")


if __name__ == "__main__":
    main()
