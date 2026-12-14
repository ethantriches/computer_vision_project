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

For a fast train/test evaluation with scatter maps (no GUI) see `src.model_eval`.

Training data: OLS is fitted on the per-point trimmed means (one row per
point and file); the MLP on every recorded frame. The unit of testing is always
a whole stimulus with all its frames: CV folds and the MLP early stopping hold
out entire points, and the report also gives the error of each stimulus' mean
prediction.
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
from src.landmarks import Landmarks
from src.features import FEATURE_SETS, features_from_landmarks, filter_per_point
from src.NeuralNetwork import MLPRegressor
from src.gaze_pipeline import GazePipeline
from src.data_gathering import DataGathering

OLS_DEGREE = 1
W_DECAY = False        # toggle: apply weight decay to the MLP (the CLI flag --w-decay also turns it on)
W_DECAY_VALUE = 0.01   # weight-decay strength used when it is on (AdamW)
TRIM_FRACTION = 0.1
OUTPUT_DIR = "data/training"


# --- Data ------------------------------------------------------------------

def is_only_y_file(path):
    """True for recordings made with `data_gathering --only-y` (the Y supplement)."""
    data = np.load(path)
    return bool(data["only_y"]) if "only_y" in data.files else False


def order_recordings(paths, include_only_y=True):
    """Grid recordings first, then the only-Y supplement (optionally dropped).

    Grid files first keeps the stimulus ids of the grid positions the same with and without
    the supplement.
    """
    flags = {p: is_only_y_file(p) for p in paths}
    kept = [p for p in paths if include_only_y or not flags[p]]
    return sorted(kept, key=lambda p: (flags[p], p))


def _select_files(name_spec=None, include_only_y=True):
    """Select the recordings to train on.

    None     -> every data/raw_data/*/*.npz (all people, all sessions; the default)
    ETHAN    -> every data/raw_data/ETHAN/ETHAN_*.npz (grid files and the *_y.npz only-Y files)
    ETHAN_2  -> that single grid file; ETHAN_2_Y -> the only-Y file ETHAN_2_y.npz
    Only-Y recordings are a supplement to the grid recordings; `include_only_y=False` leaves them out.
    Returns (label, paths).
    """
    if name_spec is None:
        paths = order_recordings(glob.glob(os.path.join(DataGathering.RAW_DATA_DIR, "*", "*.npz")), include_only_y)
        if not paths:
            raise SystemExit(f"No recordings found in {DataGathering.RAW_DATA_DIR}. "
                             "Run `python -m src.data_gathering` first.")
        return "ALL", paths

    match = DataGathering.NAME_PATTERN.fullmatch(name_spec.strip().upper())
    if match is None:
        raise SystemExit(f"Invalid name {name_spec!r}: expected ETHAN or ETHAN_<number>.")
    base, file_idx = match.group(1), match.group(2)
    suffix = DataGathering.ONLY_Y_SUFFIX if match.group(3) else ""
    folder = os.path.join(DataGathering.RAW_DATA_DIR, base)

    if file_idx is not None:
        paths = [os.path.join(folder, f"{base}_{int(file_idx)}{suffix}.npz")]
        paths = [p for p in paths if os.path.exists(p)]
    else:
        paths = sorted(glob.glob(os.path.join(folder, f"{base}_*.npz")))

    paths = order_recordings(paths, include_only_y)
    if not paths:
        available = (sorted(os.listdir(DataGathering.RAW_DATA_DIR))
                     if os.path.isdir(DataGathering.RAW_DATA_DIR) else [])
        raise SystemExit(f"No data found for {name_spec!r} in {folder}. Available names: {available}")
    return base, paths


def find_files(name_spec=None, include_only_y=False, only_files=None):
    """`_select_files` plus an optional explicit filter: `only_files` = file names such as
    ["ETHAN_0.npz", "ETHAN_0_y.npz"] (case-insensitive) to keep from the selection.

    The only-Y recordings (`*_y.npz`) are NOT used by default: they did not improve the models
    meaningfully. They are included with `include_only_y=True` or when named in `only_files`.
    """
    label, paths = _select_files(name_spec, include_only_y or bool(only_files))
    if only_files:
        wanted = {name.lower() for name in only_files}
        paths = [p for p in paths if os.path.basename(p).lower() in wanted]
        if not paths:
            raise SystemExit(f"None of {list(only_files)} is among the selected recordings.")
    return label, paths


def recording_features(data, path, feature_set):
    """Features of one recording and the rows that are kept (closed-eye rows are dropped).

    feature_set "stored" (or None) uses the filtered 7D features saved while recording. "v1", "v2",
    "v3" recompute them from the raw landmarks (recordings with format_version 2) with the definitions
    in `src.features` and apply the same filtering as in the recording. `v1` reproduces "stored".
    """
    if feature_set in (None, "stored"):
        return data["samples"], np.ones(len(data["samples"]), dtype=bool)
    if "raw_landmarks" not in data.files:
        raise SystemExit(f"{os.path.basename(path)} has no raw landmarks (recorded before format_version 2), "
                         f"so feature set {feature_set!r} cannot be computed. Use --features stored, or "
                         "select only the new recordings with --files.")
    pose = np.array([Landmarks.extract_head_pose(t) for t in data["transforms"]])
    raw = features_from_landmarks(data["raw_landmarks"], data["frame_size"], pose, feature_set)
    keep = ~np.isnan(raw).any(axis=1)
    filtered = filter_per_point(raw[keep], data["point_idxs"][keep], data["timestamps"][keep])
    return filtered, keep


def load_recordings(paths, feature_set="stored"):
    """Stack all files: features (N, 7), point_idxs (N,), file_idxs (N,), targets (N, 2) in px."""
    features, point_idxs, file_idxs, targets = [], [], [], []
    screen_sizes = set()
    for file_idx, path in enumerate(paths):
        data = np.load(path)
        screen_sizes.add(tuple(int(v) for v in data["screen_size"]))
        target_pixels = data["target_fractions"] * data["screen_size"]   # (n_points, 2)
        samples, keep = recording_features(data, path, feature_set)
        features.append(samples)
        point_idxs.append(data["point_idxs"][keep])
        file_idxs.append(np.full(len(samples), file_idx))
        targets.append(target_pixels[data["point_idxs"][keep]])
    if len(screen_sizes) > 1:
        print(f"WARNING: the files were recorded on different screen sizes {sorted(screen_sizes)}. "
              "Pixel targets are not comparable across them; the model is only valid for one screen.")
    targets = np.concatenate(targets)

    # Identify a stimulus by its screen position, not by its index inside its own file, so recordings
    # with different point sets (the 5x5 grid and the only-Y centre column) can be pooled safely.
    # Ids follow the order of first appearance, which keeps the original 0..24 numbering for grid data.
    _, first_rows, inverse = np.unique(np.round(targets, 3), axis=0, return_index=True, return_inverse=True)
    rank = np.empty(len(first_rows), dtype=int)
    rank[np.argsort(first_rows)] = np.arange(len(first_rows))
    point_ids = rank[np.ravel(inverse)]

    return (np.concatenate(features).astype(np.float64), point_ids, np.concatenate(file_idxs), targets)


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

def cross_validate(features, point_idxs, file_idxs, targets, n_folds, seed=0, weight_decay=0.0, eval_rows=None,
                   fusion="input", pose_y=(0, 1, 2), linear_skip=False):
    """Group k-fold over calibration points. Returns out-of-fold predictions per model.

    `eval_rows` (bool mask) marks the frames that are folded and scored; the other frames (the only-Y
    supplement) are training-only, and are dropped from training at the positions held out in a fold.
    The folds only depend on the eval frames, so they are the same with and without the supplement.
    """
    if eval_rows is None:
        eval_rows = np.ones(len(targets), dtype=bool)
    points = np.random.default_rng(seed).permutation(np.unique(point_idxs[eval_rows]))
    n_folds = max(2, min(n_folds, len(points)))
    folds = np.array_split(points, n_folds)

    predictions = {"OLS": np.zeros_like(targets), "MLP": np.zeros_like(targets)}
    fold_errors = {"OLS": [], "MLP": []}
    for fold_idx, held_out in enumerate(folds):
        held = np.isin(point_idxs, held_out)
        test, train = held & eval_rows, ~held
        print(f"  Fold {fold_idx + 1}/{n_folds}: holding out points {sorted(int(p) + 1 for p in held_out)}")

        mean_features, mean_targets = point_means(
            features[train], file_idxs[train], point_idxs[train], targets[train])
        models = {"OLS": OLS(degree=OLS_DEGREE).fit(mean_features, mean_targets),
                  "MLP": MLPRegressor(weight_decay=weight_decay, fusion=fusion, pose_y=pose_y,
                                        linear_skip=linear_skip).fit(
                      features[train], targets[train], groups=point_idxs[train],
                      val_pool=np.unique(point_idxs[train & eval_rows]))}
        for name, model in models.items():
            predictions[name][test] = model.predict(features[test])
            diff = predictions[name][test] - targets[test]
            fold_errors[name].append(np.hypot(diff[:, 0], diff[:, 1]).mean())
    return predictions, fold_errors


def stimulus_level_error(pred, targets, file_idxs, point_idxs):
    """Mean 2D error (px) when each stimulus is judged by the mean prediction of all its frames."""
    errors = []
    for file_idx, point_idx in np.unique(np.column_stack([file_idxs, point_idxs]), axis=0):
        mask = (file_idxs == file_idx) & (point_idxs == point_idx)
        errors.append(np.hypot(*(pred[mask].mean(axis=0) - targets[mask][0])))
    return float(np.mean(errors))


def print_cv_report(predictions, fold_errors, targets, n_files, file_idxs, point_idxs):
    print(f"\n-- Cross-validation (held-out points, {n_files} file(s)) " + "-" * 12)
    header = (f"{'model':>5}  {'R2 x':>7}  {'R2 y':>7}  {'mean 2D px':>11}  {'fold std':>9}  {'MAE x':>7}  "
              f"{'MAE y':>7}  {'RMSE x':>7}  {'RMSE y':>7}  {'stim 2D px':>11}")
    print(header)
    for name, pred in predictions.items():
        m = compute_metrics(pred, targets)
        print(f"{name:>5}  {m['r2_x']:>7.3f}  {m['r2_y']:>7.3f}  {m['mean_2d_px']:>11.1f}  "
              f"{np.std(fold_errors[name]):>9.1f}  {m['mae_x_px']:>7.1f}  {m['mae_y_px']:>7.1f}  "
              f"{m['rmse_x_px']:>7.1f}  {m['rmse_y_px']:>7.1f}  "
              f"{stimulus_level_error(pred, targets, file_idxs, point_idxs):>11.1f}")
    print("(stim 2D px: error of each stimulus' mean prediction over all its frames, averaged over stimuli)")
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
    parser.add_argument("--w-decay", action="store_true",
                        help="turn MLP weight decay on (same as setting W_DECAY = True); off by default")
    parser.add_argument("--w-decay-value", type=float, default=W_DECAY_VALUE,
                        help=f"weight-decay strength when on (default {W_DECAY_VALUE}; try 1e-3 .. 1e-1)")
    parser.add_argument("--y-supplement", action="store_true",
                        help="also use the only-Y recordings (*_y.npz) as a training-only supplement; "
                             "by default they are left out")
    parser.add_argument("--no-show", action="store_true", help="save the graph without opening a window")
    parser.add_argument("--features", default="stored", choices=["stored", *FEATURE_SETS],
                        help="feature set: 'stored' (as recorded) or v1/v2/v3 recomputed from raw landmarks; "
                             "the saved models remember it and the live pipeline uses the same one")
    parser.add_argument("--files", nargs="+", default=None,
                        help="use only these files, e.g. --files ETHAN_0.npz ETHAN_0_y.npz")
    parser.add_argument("--mlp-fusion", default="input", choices=["input", "output"],
                        help="MLP: average the two eyes before the network (input, default) or average the "
                             "per-eye predictions after it (output)")
    parser.add_argument("--mlp-y-pose", default="all", choices=list(MLPRegressor.POSE_CHOICES),
                        help="head-pose inputs of the MLP's Y network: all (yaw, pitch, roll), pitch, or none")
    parser.add_argument("--mlp-skip", action="store_true",
                        help="MLP: add a direct linear input->output path next to the hidden layer")
    args = parser.parse_args()

    base, paths = find_files(args.name, include_only_y=args.y_supplement, only_files=args.files)
    features, point_idxs, file_idxs, targets = load_recordings(paths, args.features)
    print(f"\nLoaded {len(features)} frames from {len(paths)} file(s): "
          f"{[os.path.basename(p) for p in paths]}")
    supplement = np.array([is_only_y_file(p) for p in paths])[file_idxs]   # frames of only-Y files
    eval_rows = ~supplement
    if supplement.any():
        print(f"Only-Y supplement: {supplement.sum()} frames, used for training only; "
              f"the scores below are computed on the {eval_rows.sum()} grid frames.")

    mean_features, mean_targets = point_means(features, file_idxs, point_idxs, targets)
    OLS.print_feature_diagnostics(mean_features, mean_targets)

    weight_decay = args.w_decay_value if (W_DECAY or args.w_decay) else 0.0
    print(f"MLP weight decay: {weight_decay if weight_decay > 0 else 'off'}")
    print("Cross-validating...")
    predictions, fold_errors = cross_validate(features, point_idxs, file_idxs, targets, args.folds,
                                              weight_decay=weight_decay, eval_rows=eval_rows,
                                              fusion=args.mlp_fusion,
                                              pose_y=MLPRegressor.POSE_CHOICES[args.mlp_y_pose],
                                              linear_skip=args.mlp_skip)
    print_cv_report({name: pred[eval_rows] for name, pred in predictions.items()}, fold_errors,
                    targets[eval_rows], len(paths), file_idxs[eval_rows], point_idxs[eval_rows])

    print("Fitting final models on all data...")
    ols = OLS(degree=OLS_DEGREE).fit(mean_features, mean_targets)
    mlp = MLPRegressor(weight_decay=weight_decay, fusion=args.mlp_fusion,
                       pose_y=MLPRegressor.POSE_CHOICES[args.mlp_y_pose], linear_skip=args.mlp_skip)
    mlp.fit(features, targets, progress=print_training_progress, groups=point_idxs,
            val_pool=np.unique(point_idxs[eval_rows]))

    # Reference OLS for the graph: fitted on the MLP's training points only, so the
    # validation points are unseen by both models.
    train_rows = mlp.train_idxs
    ols_reference = OLS(degree=OLS_DEGREE).fit(*point_means(
        features[train_rows], file_idxs[train_rows], point_idxs[train_rows], targets[train_rows]))
    print()

    for model_type, model in (("ols", ols), ("mlp", mlp)):
        model.feature_set = "v1" if args.features == "stored" else args.features   # 'stored' is the v1 definition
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
