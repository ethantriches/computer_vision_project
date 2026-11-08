"""Plot the shape of the recorded data: each gaze parameter against screen position.

Run from the project root:

    python -m src.data_shapes                  # ALL recordings in data/raw_data (default)
    python -m src.data_shapes --name ETHAN     # only ETHAN's files

One image per parameter (lx, ly, rx, ry, yaw, pitch, roll) in images/data_shapes/.
Each image has two panels, the parameter against screen X and against screen Y.
A marker is the trimmed mean of the frames of one calibration point; its vertical
bar is the frame-to-frame spread (+-1 std) inside that point. The correlation r
between the per-point means and the screen coordinate is in the legend.
Colour = person, marker shape = session of that person.
"""

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import trim_mean

from src.regression import OLS
from src.training import find_files, load_recordings, TRIM_FRACTION

OUTPUT_DIR = "images/data_shapes"

# Categorical palette, fixed order (one colour per person).
PERSON_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
SESSION_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def summarise_points(features, file_idxs, point_idxs, targets):
    """Per (file, point): file index, mean features, std features, target (px)."""
    rows_file, rows_mean, rows_std, rows_target = [], [], [], []
    for file_idx, point_idx in np.unique(np.column_stack([file_idxs, point_idxs]), axis=0):
        mask = (file_idxs == file_idx) & (point_idxs == point_idx)
        rows_file.append(file_idx)
        rows_mean.append(trim_mean(features[mask], TRIM_FRACTION, axis=0))
        rows_std.append(features[mask].std(axis=0))
        rows_target.append(targets[mask][0])
    return np.array(rows_file), np.array(rows_mean), np.array(rows_std), np.array(rows_target)


def file_styles(paths):
    """Colour per person and marker per session, from file names like ETHAN_1.npz."""
    labels = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    people = sorted({label.rsplit("_", 1)[0] for label in labels})
    if len(people) > len(PERSON_COLOURS):
        raise SystemExit(f"At most {len(PERSON_COLOURS)} people can be plotted, got {len(people)}.")
    sessions_seen = {}
    styles = []
    for label in labels:
        person = label.rsplit("_", 1)[0]
        session = sessions_seen[person] = sessions_seen.get(person, -1) + 1
        styles.append((label, PERSON_COLOURS[people.index(person)],
                       SESSION_MARKERS[session % len(SESSION_MARKERS)]))
    return styles


def plot_parameter(feature_idx, feature_name, rows, styles, screen_size, save_path):
    row_file, row_mean, row_std, row_target = rows
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=SURFACE)
    n_files = len(styles)

    for axis, (ax, axis_name) in enumerate(zip(axes, ("X", "Y"))):
        jitter_step = 0.012 * screen_size[axis]   # keeps sessions on the same grid column visible
        for file_idx, (label, colour, marker) in enumerate(styles):
            mask = row_file == file_idx
            position = row_target[mask, axis]
            values = row_mean[mask, feature_idx]
            r = np.corrcoef(position, values)[0, 1] if values.std() > 0 else float("nan")
            ax.errorbar(position + (file_idx - (n_files - 1) / 2) * jitter_step, values,
                        yerr=row_std[mask, feature_idx], fmt=marker, color=colour, ms=6,
                        elinewidth=0.9, capsize=0, alpha=0.9, label=f"{label}   r = {r:+.2f}")

        ax.set_facecolor(SURFACE)
        ax.set_title(f"{feature_name} vs screen {axis_name}", color=INK, fontsize=12, loc="left")
        ax.set_xlabel(f"Screen {axis_name} (px)", color=MUTED)
        ax.set_ylabel(feature_name, color=MUTED)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED)
        ax.legend(frameon=False, labelcolor=INK, fontsize=8.5)

    fig.suptitle(f"Parameter: {feature_name}", color=INK, fontsize=14, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Marker = per-point mean, bar = frame-to-frame spread (+-1 std) within the point.",
             fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot each gaze parameter against screen position.")
    parser.add_argument("--name", help="restrict to ETHAN or ETHAN_2; by default ALL recordings are used")
    args = parser.parse_args()

    _, paths = find_files(args.name)
    features, point_idxs, file_idxs, targets = load_recordings(paths)
    rows = summarise_points(features, file_idxs, point_idxs, targets)
    styles = file_styles(paths)
    screen_size = targets.max(axis=0) / 0.9   # the grid reaches 90% of the screen; only used to scale the jitter

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for feature_idx, feature_name in enumerate(OLS.FEATURE_NAMES):
        save_path = os.path.join(OUTPUT_DIR, f"{feature_name}.png")
        plot_parameter(feature_idx, feature_name, rows, styles, screen_size, save_path)
        print(f"Saved {save_path}")


if __name__ == "__main__":
    main()
