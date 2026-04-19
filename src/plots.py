import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_calibration_error_data(distances, threshold: float):
    """Plot per-sample calibration distance against a threshold line."""
    distances = np.asarray(distances, dtype=np.float64)
    if distances.size == 0:
        print("No data to plot.")
        return

    x = np.arange(len(distances))
    plt.figure(figsize=(10, 5))
    plt.plot(x, distances, label='Gaze-to-target distance (px)')
    plt.axhline(threshold, color='r', linestyle='--', label=f'Threshold = {threshold}px')
    plt.xlabel('Test sample')
    plt.ylabel('Distance (pixels)')
    plt.title('Calibration accuracy over time')
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_gaze_scatter(log_calibration, stimulus_positions):
    """Scatter plot of predicted gaze (red) vs stimulus targets (blue)."""
    if not log_calibration:
        print("No calibration data to plot.")
        return

    data = np.array(log_calibration, dtype=np.float64)
    gaze_x, gaze_y = data[:, 0], data[:, 1]

    stim = np.array(stimulus_positions, dtype=np.float64)
    stim_x, stim_y = stim[:, 0], stim[:, 1]

    plt.figure(figsize=(10, 7))
    ax = plt.gca()

    ax.scatter(gaze_x, gaze_y, c='red', s=10, alpha=0.4, label='Predicted gaze')
    ax.scatter(stim_x, stim_y, c='blue', s=120, marker='o', zorder=5, label='Stimulus')

    ax.set_xlabel('Screen X (px)')
    ax.set_ylabel('Screen Y (px)')
    ax.set_title('Gaze scatter vs stimulus positions')
    ax.invert_yaxis()
    ax.legend()
    plt.tight_layout()
    plt.show()
    
def plot_KDE(distances : np.ndarray):
    """Plot a kernel density estimate of the distance distribution."""
    distances = np.asarray(distances, dtype=np.float64)
    if distances.size == 0:
        print("No data to plot.")
        return

    plt.figure(figsize=(8, 4))
    plt.hist(distances, bins=30, density=True, alpha=0.6, color='g', label='Distance histogram')
    sns.kdeplot(distances, color='blue', label='KDE')
    plt.xlabel('Distance (pixels)')
    plt.ylabel('Density')
    plt.title('Distribution of gaze-to-target distances')
    plt.tight_layout()
    plt.show()