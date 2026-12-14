import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src import utility

def plot_residual_error_x(point_x: list, x_hat: list, save_path: str = None) -> None:
    """Scatter of true X vs residual (true_x - pred_x)."""
    point_x = np.asarray(point_x, dtype=np.float64)
    x_hat = np.asarray(x_hat, dtype=np.float64)
    if point_x.size == 0:
        print("No data to plot.")
        return

    residual = point_x - x_hat
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(point_x, residual, s=10, alpha=0.5, color='steelblue')
    ax.axhline(0, color='r', linestyle='--')
    ax.set_xlabel('True X (px)')
    ax.set_ylabel('Residual X  (true − pred, px)')
    ax.set_title('Residual error — X axis')
    fig.tight_layout()
    if save_path:
        utility.save_figure(fig, save_path)
    plt.show()


def plot_residual_error_y(point_y: list, y_hat: list, save_path: str = None) -> None:
    """Scatter of true Y vs residual (true_y - pred_y)."""
    point_y = np.asarray(point_y, dtype=np.float64)
    y_hat = np.asarray(y_hat, dtype=np.float64)
    if point_y.size == 0:
        print("No data to plot.")
        return

    residual = point_y - y_hat
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(point_y, residual, s=10, alpha=0.5, color='darkorange')
    ax.axhline(0, color='r', linestyle='--')
    ax.set_xlabel('True Y (px)')
    ax.set_ylabel('Residual Y  (true − pred, px)')
    ax.set_title('Residual error — Y axis')
    fig.tight_layout()
    if save_path:
        utility.save_figure(fig, save_path)
    plt.show()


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


def plot_gaze_scatter(log_calibration, stimulus_positions, save_path: str = None,
                      title: str = None, show: bool = True):
    """Scatter plot of predicted gaze (red) vs stimulus targets (blue).

    `log_calibration` rows are (pred_x, pred_y, target_x, target_y), one per frame.
    With show=False the figure is saved (if save_path) and closed instead of displayed.
    """
    if len(log_calibration) == 0:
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
    ax.set_title(title or 'Gaze scatter vs stimulus positions')
    ax.invert_yaxis()
    ax.legend()
    fig.tight_layout()
    if save_path:
        utility.save_figure(fig, save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_gaze_scatter_panels(panels, stimulus_positions, save_path: str = None,
                             title: str = None, show: bool = True):
    """Stack several gaze scatters (one per model) in a n x 1 grid with shared axes.

    `panels` is a list of (panel_title, log_calibration), rows (pred_x, pred_y, target_x, target_y).
    Predicted gaze is red, stimulus targets are blue, as in `plot_gaze_scatter`.
    """
    stim = np.array(stimulus_positions, dtype=np.float64)
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 6.2 * len(panels)), sharex=True, sharey=True,
                             squeeze=False)
    for ax, (panel_title, log_calibration) in zip(axes[:, 0], panels):
        data = np.array(log_calibration, dtype=np.float64)
        ax.scatter(data[:, 0], data[:, 1], c='red', s=10, alpha=0.4, label='Predicted gaze')
        ax.scatter(stim[:, 0], stim[:, 1], c='blue', s=120, marker='o', zorder=5, label='Stimulus')
        ax.set_ylabel('Screen Y (px)')
        ax.set_title(panel_title)
    axes[-1, 0].set_xlabel('Screen X (px)')
    axes[0, 0].invert_yaxis()   # shared y axis: inverts every panel
    axes[0, 0].legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        utility.save_figure(fig, save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)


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
