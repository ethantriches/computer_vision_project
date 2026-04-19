import numpy as np
import matplotlib.pyplot as plt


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