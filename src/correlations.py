"""Pearson correlations between the gaze predictors and the screen position.

Run from the project root:

    python -m src.correlations                       # all ETHAN sessions with raw landmarks, v2 features

Tables (CSV) and a figure of the matrix are written to images/data_shapes/tables/:

  pearson_matrix_<NAME>_<features>.csv / .png        9 x 9: lx, ly, rx, ry, yaw, pitch, roll, screen_x, screen_y
                                                     (all frames of all sessions stacked)
  pearson_targets_by_session_<NAME>_<features>.csv   each predictor against screen_x and screen_y, per session,
                                                     pooled, and mean / sd over sessions
  pearson_v1_vs_v2_<NAME>.csv                        the same correlations for the original (v1) and the
                                                     corner-line (v2) vertical iris feature, frame level and
                                                     level of the per-position means
"""

import argparse
import os

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.regression import OLS
from src.training import find_files, load_recordings, point_means, FEATURE_SETS

TABLES_DIR = "images/data_shapes/tables"
PREDICTORS = list(OLS.FEATURE_NAMES)            # lx, ly, rx, ry, yaw, pitch, roll
VARIABLES = PREDICTORS + ["screen_x", "screen_y"]
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def correlation_with_targets(features, targets):
    """(7, 2) Pearson r of every predictor with screen_x and screen_y."""
    out = np.zeros((features.shape[1], 2))
    for axis in range(2):
        for j in range(features.shape[1]):
            out[j, axis] = np.corrcoef(features[:, j], targets[:, axis])[0, 1]
    return out


def plot_matrix(matrix, save_path, title, footer):
    cmap = sns.diverging_palette(25, 250, s=80, l=55, center="light", as_cmap=True)   # orange - neutral - blue
    fig, ax = plt.subplots(figsize=(8.6, 7.2), facecolor=SURFACE)
    sns.heatmap(matrix, ax=ax, cmap=cmap, vmin=-1, vmax=1, center=0, annot=True, fmt=".2f", square=True,
                annot_kws={"fontsize": 9}, linewidths=1.0, linecolor=SURFACE,
                cbar_kws={"label": "Pearson r", "shrink": 0.8})
    ax.axhline(len(PREDICTORS), color=INK, lw=1.6)      # separate predictors from screen coordinates
    ax.axvline(len(PREDICTORS), color=INK, lw=1.6)
    ax.tick_params(colors=MUTED, rotation=0)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    fig.text(0.01, 0.01, footer, fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Pearson correlations of the gaze predictors.")
    parser.add_argument("--name", default="ETHAN")
    parser.add_argument("--files", nargs="+", default=None)
    parser.add_argument("--features", default="v2", choices=list(FEATURE_SETS))
    args = parser.parse_args()

    label, paths = find_files(args.name, only_files=args.files)
    usable = [p for p in paths if "raw_landmarks" in np.load(p).files]
    names = [os.path.splitext(os.path.basename(p))[0] for p in usable]
    os.makedirs(TABLES_DIR, exist_ok=True)

    features, point_idxs, file_idxs, targets = load_recordings(usable, args.features)
    print(f"{len(features)} frames from {names}, feature set {args.features}")

    # 1. full matrix, all frames stacked
    data = pd.DataFrame(np.column_stack([features, targets]), columns=VARIABLES)
    matrix = data.corr(method="pearson")
    stem = f"{label}_{args.features}"
    matrix.round(4).to_csv(os.path.join(TABLES_DIR, f"pearson_matrix_{stem}.csv"))
    plot_matrix(matrix, os.path.join(TABLES_DIR, f"pearson_matrix_{stem}.png"),
                f"Pearson correlation of the predictors and the screen position - {label} ({args.features})",
                f"{len(features)} frames, {len(names)} sessions stacked. Orange = negative, blue = positive.")

    # 2. predictors vs screen coordinates, per session / pooled / mean over sessions
    per_session = {name: correlation_with_targets(features[file_idxs == i], targets[file_idxs == i])
                   for i, name in enumerate(names)}
    pooled = correlation_with_targets(features, targets)
    by_session = pd.DataFrame(index=PREDICTORS)
    for axis, axis_name in enumerate(("x", "y")):
        for name in names:
            by_session[f"r_{axis_name}_{name}"] = per_session[name][:, axis]
        by_session[f"r_{axis_name}_pooled"] = pooled[:, axis]
        session_values = np.array([per_session[name][:, axis] for name in names])
        by_session[f"r_{axis_name}_mean"] = session_values.mean(axis=0)
        by_session[f"r_{axis_name}_sd"] = session_values.std(axis=0, ddof=1)
    by_session.round(4).to_csv(os.path.join(TABLES_DIR, f"pearson_targets_by_session_{stem}.csv"))

    # 3. original (v1) against corner-line (v2) features, frame level and position-mean level
    rows = {}
    for feature_set in ("v1", "v2"):
        f, p, fi, t = load_recordings(usable, feature_set)
        frame = correlation_with_targets(f, t)
        mean_f, mean_t = point_means(f, fi, p, t)           # one row per (session, position)
        means = correlation_with_targets(mean_f, mean_t)
        for j, predictor in enumerate(PREDICTORS):
            rows.setdefault(predictor, {})
            rows[predictor].update({f"{feature_set}_r_x_frames": frame[j, 0], f"{feature_set}_r_y_frames": frame[j, 1],
                                    f"{feature_set}_r_x_position_means": means[j, 0],
                                    f"{feature_set}_r_y_position_means": means[j, 1]})
    comparison = pd.DataFrame(rows).T
    comparison.round(4).to_csv(os.path.join(TABLES_DIR, f"pearson_v1_vs_v2_{label}.csv"))

    pd.set_option("display.width", 200)
    print("\nPearson r of each predictor with the screen coordinates (all frames, per session and pooled)")
    print(by_session.round(2).to_string())
    print("\nv1 (lid-midpoint reference) vs v2 (corner-line reference), frame level and per-position means")
    print(comparison.round(2).to_string())
    print(f"\nSaved tables to {TABLES_DIR}/")


if __name__ == "__main__":
    main()
