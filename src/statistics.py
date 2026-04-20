import numpy as np


def compute_error_rate(distances, threshold: float) -> float:
    """Percentage of samples whose distance exceeds the threshold.

    Args:
        distances: iterable of per-sample gaze-to-target distances (pixels).
        threshold: distance in pixels above which a sample is counted as error.

    Returns:
        Error rate as a percentage (0-100).
    """
    distances = np.asarray(distances, dtype=np.float64)
    if distances.size == 0:
        return 0.0
    return float(np.mean(distances > threshold) * 100.0)


def compute_mean_error(distances) -> float:
    """Mean distance in pixels over all samples."""
    distances = np.asarray(distances, dtype=np.float64)
    if distances.size == 0:
        return 0.0
    return float(np.mean(distances))

