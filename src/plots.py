import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src import utility


def plot_calibration_error_data(distances, threshold: float, save_path: str = None):
    """Plot per-sample calibration distance against a threshold line."""
    distances = np.asarray(distances, dtype=np.float64)
    if distances.size == 0:
        print("No data to plot.")
        return

    x = np.arange(len(distances))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, distances, label='Gaze-to-target distance (px)')
    ax.axhline(threshold, color='r', linestyle='--', label=f'Threshold = {threshold}px')
    ax.set_xlabel('Test sample')
    ax.set_ylabel('Distance (pixels)')
    ax.set_title('Calibration accuracy over time')
    ax.legend()
    fig.tight_layout()
    if save_path:
        utility.save_figure(fig, save_path)
    plt.show()


def plot_gaze_scatter(log_calibration, stimulus_positions, save_path: str = None):
    """Scatter plot of predicted gaze (red) vs stimulus targets (blue)."""
    if not log_calibration:
        print("No calibration data to plot.")
        return

    data = np.array(log_calibration, dtype=np.float64)
    gaze_x, gaze_y = data[:, 0], data[:, 1]

    stim = np.array(stimulus_positions, dtype=np.float64)
    stim_x, stim_y = stim[:, 0], stim[:, 1]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(gaze_x, gaze_y, c='red', s=10, alpha=0.4, label='Predicted gaze')
    ax.scatter(stim_x, stim_y, c='blue', s=120, marker='o', zorder=5, label='Stimulus')
    ax.set_xlabel('Screen X (px)')
    ax.set_ylabel('Screen Y (px)')
    ax.set_title('Gaze scatter vs stimulus positions')
    ax.invert_yaxis()
    ax.legend()
    fig.tight_layout()
    if save_path:
        utility.save_figure(fig, save_path)
    plt.show()


def plot_KDE(distances: np.ndarray, save_path: str = None):
    """Plot a kernel density estimate of the distance distribution."""
    distances = np.asarray(distances, dtype=np.float64)
    if distances.size == 0:
        print("No data to plot.")
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(distances, bins=30, density=True, alpha=0.6, color='g', label='Distance histogram')
    sns.kdeplot(distances, ax=ax, color='blue', label='KDE')
    ax.set_xlabel('Distance (pixels)')
    ax.set_ylabel('Density')
    ax.set_title('Distribution of gaze-to-target distances')
    fig.tight_layout()
    if save_path:
        utility.save_figure(fig, save_path)
    plt.show()
