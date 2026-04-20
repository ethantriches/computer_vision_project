"""Gaze-to-screen regression (horizontal only).

Predicts screen_x only. The vertical signal from iris landmarks is below the
noise floor for this setup, so screen_y is fixed to the vertical screen center
by the caller.

Design: 2-parameter model using only the horizontal mean of left/right eyes:

    mean_x = (lx + rx) / 2
    screen_x = w0 + w1*mean_x      (2 params)

With 9 calibration points and 2 parameters the system has 7 degrees of
freedom. mean_y was dropped because the vertical iris signal is below the
noise floor for this 1-D horizontal tracking setup.
"""

import numpy as np


def _design_row(features: np.ndarray) -> np.ndarray:
    """Build a 2-element design row from a 4D feature vector."""
    f = np.asarray(features, dtype=np.float64).reshape(4)
    return np.array([1.0, f[0], f[2]], dtype=np.float64)  # bias + left_x + right_x


def build_design_matrix(feature_matrix: np.ndarray) -> np.ndarray:
    """Build an (N, 3) design matrix from an (N, 4) feature matrix."""
    feature_matrix = np.asarray(feature_matrix, dtype=np.float64)
    return np.vstack([_design_row(row) for row in feature_matrix])


def fit_polynomial(gaze_features: np.ndarray, screen_points: np.ndarray) -> np.ndarray:
    """Fit the gaze-to-screen_x mapping.

    Args:
        gaze_features: (N, 4) array — (lx, ly, rx, ry) per calibration point.
        screen_points: (N, 2) array of target pixel coordinates (only col 0 used).

    Returns:
        coeffs_x: (2,) array of coefficients for predicting screen_x.
    """
    
    gaze_features = np.asarray(gaze_features, dtype=np.float64)
    screen_points = np.asarray(screen_points, dtype=np.float64)

    if gaze_features.shape[0] < 3:
        raise ValueError(
            f"Need at least 3 calibration points for this model, got "
            f"{gaze_features.shape[0]}."
        )
    if gaze_features.shape[1] != 4:
        raise ValueError(
            f"Expected 4-dimensional gaze features, got "
            f"{gaze_features.shape[1]}-d."
        )

    A = build_design_matrix(gaze_features)
    coeffs_x, *_ = np.linalg.lstsq(A, screen_points[:, 0], rcond=None)
    return coeffs_x


def apply_polynomial(features, coeffs_x: np.ndarray) -> float:
    """Map a single 4D gaze feature vector to a screen x coordinate."""
    row = _design_row(features)
    return float(np.dot(row, coeffs_x))


def save_coefficients(path: str, coeffs_x: np.ndarray):
    np.savez(path, coeffs_x=coeffs_x)


def load_coefficients(path: str) -> np.ndarray:
    data = np.load(path)
    return data["coeffs_x"]