"""Train and evaluate the gaze models (OLS and MLP) on recorded raw data.

Run from the project root, nothing else needed:

    python -m src.training                  # ALL recordings in data/raw_data (default)
    python -m src.training --name ETHAN     # only ETHAN's files, pooled
    python -m src.training --name ETHAN_2   # only data/raw_data/ETHAN/ETHAN_2.npz

What it does:
1. Cross-validation (folds hold out whole calibration POINTS, because frames of
   one point are near-duplicates and would leak): prints R^2 and the average
   error in px for both models, computed on out-of-fold predictions.
2. Final fit on all data of both models; saves them where `GazePipeline` loads them.
3. Loss-per-epoch graph for both models (data/training/loss_per_epoch_<NAME>.png).

Training data: OLS is fitted on the per-point trimmed means (one row per
point and file); the MLP on every recorded frame.
"""

import argparse
import glob
import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy.stats import trim_mean

from src.regression import OLS
from src.NeuralNetwork import MLPRegressor
from src.gaze_pipeline import GazePipeline
from src.data_gathering import DataGathering

OLS_DEGREE = 1
TRIM_FRACTION = 0.1
OUTPUT_DIR = "data/training"


# --- Data ------------------------------------------------------------------

def find_files(name_spec=None):
    """Select the recordings to train on.

    None     -> every data/raw_data/*/*.npz (all people, all sessions; the default)
    ETHAN    -> every data/raw_data/ETHAN/ETHAN_*.npz
    ETHAN_2  -> that single file
    Returns (label, paths).
    """
    if name_spec is None:
        paths = sorted(glob.glob(os.path.join(DataGathering.RAW_DATA_DIR, "*", "*.npz")))
        if not paths:
            raise SystemExit(f"No recordings found in {DataGathering.RAW_DATA_DIR}. "
                             "Run `python -m src.data_gathering` first.")
        return "ALL", paths

    match = DataGathering.NAME_PATTERN.fullmatch(name_spec.strip().upper())
    if match is None:
        raise SystemExit(f"Invalid name {name_spec!r}: expected ETHAN or ETHAN_<number>.")
    base, file_idx = match.group(1), match.group(2)
    folder = os.path.join(DataGathering.RAW_DATA_DIR, base)

    if file_idx is not None:
        paths = [os.path.join(folder, f"{base}_{int(file_idx)}.npz")]
        paths = [p for p in paths if os.path.exists(p)]
    else:
        paths = sorted(glob.glob(os.path.join(folder, f"{base}_*.npz")))

    if not paths:
        available = (sorted(os.listdir(DataGathering.RAW_DATA_DIR))
                     if os.path.isdir(DataGathering.RAW_DATA_DIR) else [])
        raise SystemExit(f"No data found for {name_spec!r} in {folder}. Available names: {available}")
    return base, paths


def load_recordings(paths):
    """Stack all files: features (N, 7), point_idxs (N,), file_idxs (N,), targets (N, 2) in px."""
    features, point_idxs, file_idxs, targets = [], [], [], []
    screen_sizes = set()
    for file_idx, path in enumerate(paths):
        data = np.load(path)
        screen_sizes.add(tuple(int(v) for v in data["screen_size"]))
        target_pixels = data["target_fractions"] * data["screen_size"]   # (n_points, 2)
        features.append(data["samples"])
        point_idxs.append(data["point_idxs"])
        file_idxs.append(np.full(len(data["samples"]), file_idx))
        targets.append(target_pixels[data["point_idxs"]])
    if len(screen_sizes) > 1:
        print(f"WARNING: the files were recorded on different screen sizes {sorted(screen_sizes)}. "
              "Pixel targets are not comparable across them; the model is only valid for one screen.")
    return (np.concatenate(features).astype(np.float64), np.concatenate(point_idxs),
            np.concatenate(file_idxs), np.concatenate(targets))


def point_means(features, file_idxs, point_idxs, targets):
    """Trimmed mean of the frames of each (file, point): one row per pair."""
    mean_features, mean_targets = [], []
    for file_idx, point_idx in np.unique(np.column_stack([file_idxs, point_idxs]), axis=0):
        mask = (file_idxs == file_idx) & (point_idxs == point_idx)
        mean_features.append(trim_mean(features[mask], TRIM_FRACTION, axis=0))
        mean_targets.append(targets[mask][0])
    return np.array(mean_features), np.array(mean_targets)


# --- Metrics ---------------------------------------------------------------

def compute_metrics(pred, true):
    diff = pred - true
    ss_res = (diff ** 2).sum(axis=0)
    ss_tot = ((true - true.mean(axis=0)) ** 2).sum(axis=0)
    r2 = 1.0 - ss_res / ss_tot
    return {
        "r2_x": r2[0], "r2_y": r2[1],
        "mean_2d_px": np.hypot(diff[:, 0], diff[:, 1]).mean(),
        "mae_x_px": np.abs(diff[:, 0]).mean(), "mae_y_px": np.abs(diff[:, 1]).mean(),
        "rmse_x_px": np.sqrt((diff[:, 0] ** 2).mean()), "rmse_y_px": np.sqrt((diff[:, 1] ** 2).mean()),
    }


# --- Cross-validation ------------------------------------------------------

def cross_validate(features, point_idxs, file_idxs, targets, n_folds, seed=0, weight_decay=0.0):
    """Group k-fold over calibration points. Returns out-of-fold predictions per model."""
    points = np.random.default_rng(seed).permutation(np.unique(point_idxs))
    n_folds = max(2, min(n_folds, len(points)))
    folds = np.array_split(points, n_folds)

    predictions = {"OLS": np.zeros_like(targets), "MLP": np.zeros_like(targets)}
    fold_errors = {"OLS": [], "MLP": []}
    for fold_idx, held_out in enumerate(folds):
        test = np.isin(point_idxs, held_out)
        train = ~test
        print(f"  Fold {fold_idx + 1}/{n_folds}: holding out points {sorted(int(p) + 1 for p in held_out)}")

        mean_features, mean_targets = point_means(
            features[train], file_idxs[train], point_idxs[train], targets[train])
        models = {"OLS": OLS(degree=OLS_DEGREE).fit(mean_features, mean_targets),
                  "MLP": MLPRegressor(weight_decay=weight_decay).fit(features[train], targets[train], groups=point_idxs[train])}
        for name, model in models.items():
            predictions[name][test] = model.predict(features[test])
            diff = predictions[name][test] - targets[test]
            fold_errors[name].append(np.hypot(diff[:, 0], diff[:, 1]).mean())
    return predictions, fold_errors


def print_cv_report(predictions, fold_errors, targets, n_files):
    print(f"\n-- Cross-validation (held-out points, {n_files} file(s)) " + "-" * 12)
    header = f"{'model':>5}  {'R2 x':>7}  {'R2 y':>7}  {'mean 2D px':>11}  {'fold std':>9}  {'MAE x':>7}  {'MAE y':>7}  {'RMSE x':>7}  {'RMSE y':>7}"
    print(header)
    for name, pred in predictions.items():
        m = compute_metrics(pred, targets)
        print(f"{name:>5}  {m['r2_x']:>7.3f}  {m['r2_y']:>7.3f}  {m['mean_2d_px']:>11.1f}  "
              f"{np.std(fold_errors[name]):>9.1f}  {m['mae_x_px']:>7.1f}  {m['mae_y_px']:>7.1f}  "
              f"{m['rmse_x_px']:>7.1f}  {m['rmse_y_px']:>7.1f}")
    print("-" * len(header) + "\n")


# --- Loss-per-epoch graph --------------------------------------------------

def plot_loss_per_epoch(mlp, ols, features, targets, save_path, title):
    """MLP train/val RMSE (px) per epoch, with OLS as flat reference lines.

    OLS is solved in closed form, so it has no epochs: its dashed lines are its
    final loss on the same train / validation rows the MLP used.
    """
    train_colour, val_colour = "#2a78d6", "#eb6834"
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"

    ols_pred = ols.predict(features)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor="#fcfcfb")
    for axis, (ax, axis_name) in enumerate(zip(axes, ("X", "Y"))):
        history = mlp.history[axis]
        epochs = np.arange(1, len(history["train"]) + 1)
        scale = mlp.target_std[axis]                       # standardised -> px
        train_px = np.sqrt(history["train"]) * scale
        val_px = np.sqrt(history["val"]) * scale
        best_epoch = int(np.argmin(history["val"])) + 1

        def ols_rmse(rows):
            return float(np.sqrt(np.mean((ols_pred[rows, axis] - targets[rows, axis]) ** 2)))

        ax.set_facecolor("#fcfcfb")
        ax.plot(epochs, train_px, color=train_colour, lw=1.8, label="MLP train")
        ax.plot(epochs, val_px, color=val_colour, lw=1.8, label="MLP validation (held-out points)")
        ax.axhline(ols_rmse(mlp.train_idxs), color=train_colour, lw=1.4, ls="--", label="OLS train")
        ax.axhline(ols_rmse(mlp.val_idxs), color=val_colour, lw=1.4, ls="--", label="OLS validation")
        ax.axvline(best_epoch, color=muted, lw=1, ls=":")
        ax.text(best_epoch, 0.5, f"best epoch {best_epoch} ", fontsize=9, color=muted, rotation=90,
                ha="right", va="center", transform=ax.get_xaxis_transform())
        ax.set_yscale("log")   # the loss drops by orders of magnitude in the first epochs
        for axis_formatter in (ax.yaxis.set_major_formatter, ax.yaxis.set_minor_formatter):
            axis_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))   # plain px, no 10^n

        ax.set_title(f"{axis_name} coordinate", color=ink, fontsize=12, loc="left")
        ax.set_xlabel("Epoch", color=muted)
        ax.set_ylabel("RMSE (px)", color=muted)
        ax.grid(True, color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=muted)
        ax.legend(frameon=False, labelcolor=ink, fontsize=9, loc="upper right")

    fig.suptitle(f"Loss per epoch - {title}", color=ink, fontsize=14, x=0.01, ha="left")
    fig.text(0.01, 0.01, "OLS is solved in closed form (no epochs): dashed lines show its final loss, "
             "fitted on the same training points, on the same train/validation rows.", fontsize=9, color=muted)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    print(f"Saved loss graph to {save_path}")


# --- Main ------------------------------------------------------------------

def print_training_progress(fraction):
    print(f"\r  Training MLP: {fraction * 100:3.0f}%", end="", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the gaze models on recorded data.")
    parser.add_argument("--name", help="restrict to ETHAN (all of their files) or ETHAN_2 (one file); "
                                       "by default ALL recordings in data/raw_data are used")
    parser.add_argument("--folds", type=int, default=5, help="cross-validation folds (default 5)")
    parser.add_argument("--weight-decay", type=float, default=0.0,
                        help="MLP weight decay (AdamW); 0 = off (default), try 1e-3 .. 1e-1")
    parser.add_argument("--no-show", action="store_true", help="save the graph without opening a window")
    args = parser.parse_args()

    base, paths = find_files(args.name)
    features, point_idxs, file_idxs, targets = load_recordings(paths)
    print(f"\nLoaded {len(features)} frames from {len(paths)} file(s): "
          f"{[os.path.basename(p) for p in paths]}")

    mean_features, mean_targets = point_means(features, file_idxs, point_idxs, targets)
    OLS.print_feature_diagnostics(mean_features, mean_targets)

    print(f"MLP weight decay: {args.weight_decay if args.weight_decay > 0 else 'off'}")
    print("Cross-validating...")
    predictions, fold_errors = cross_validate(features, point_idxs, file_idxs, targets, args.folds,
                                                  weight_decay=args.weight_decay)
    print_cv_report(predictions, fold_errors, targets, len(paths))

    print("Fitting final models on all data...")
    ols = OLS(degree=OLS_DEGREE).fit(mean_features, mean_targets)
    mlp = MLPRegressor(weight_decay=args.weight_decay)
    mlp.fit(features, targets, progress=print_training_progress, groups=point_idxs)

    # Reference OLS for the graph: fitted on the MLP's training points only, so the
    # validation points are unseen by both models.
    train_rows = mlp.train_idxs
    ols_reference = OLS(degree=OLS_DEGREE).fit(*point_means(
        features[train_rows], file_idxs[train_rows], point_idxs[train_rows], targets[train_rows]))
    print()

    for model_type, model in (("ols", ols), ("mlp", mlp)):
        path = GazePipeline.MODEL_PATHS[model_type]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model.save(path)
        print(f"Saved {model_type.upper()} model to {path}")

    label = os.path.splitext(os.path.basename(paths[0]))[0] if len(paths) == 1 else base
    plot_loss_per_epoch(mlp, ols_reference, features, targets,
                        os.path.join(OUTPUT_DIR, f"loss_per_epoch_{label}.png"), title=label)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
