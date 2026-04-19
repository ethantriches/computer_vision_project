"""Gaze-to-screen regression.

Design choice: we use a 4-dimensional gaze feature (left_x, left_y, right_x,
right_y) and fit an affine model plus each feature's square:

    screen = w0 + w1*lx + w2*ly + w3*rx + w4*ry
                 + w5*lx^2 + w6*ly^2 + w7*rx^2 + w8*ry^2      (9 params)

With 9 calibration points and 9 parameters this is exactly-determined — no
regularization needed, and the system is well-conditioned because the 4 input
features span more directions than a 2D feature could.

Pure cross-terms (lx*rx, lx*ly, etc.) are omitted because (a) they would make
the system under-determined, and (b) left and right eye gaze are strongly
correlated so cross-terms add little independent information.
"""

import numpy as np


def _design_row(features: np.ndarray) -> np.ndarray:
    """Build a 9-element design row from a 4D feature vector."""
    f = np.asarray(features, dtype=np.float64).reshape(4)
    return np.array([
        1.0,
        f[0], f[1], f[2], f[3],
        f[0] * f[0], f[1] * f[1], f[2] * f[2], f[3] * f[3],
    ])


def build_design_matrix(feature_matrix: np.ndarray) -> np.ndarray:
    """Build an (N, 9) design matrix from an (N, 4) feature matrix."""
    feature_matrix = np.asarray(feature_matrix, dtype=np.float64)
    return np.vstack([_design_row(row) for row in feature_matrix])


def fit_polynomial(gaze_features: np.ndarray, screen_points: np.ndarray):
    """Fit the gaze-to-screen mapping.

    Args:
        gaze_features: (N, 4) array — (lx, ly, rx, ry) per calibration point.
        screen_points: (N, 2) array of target pixel coordinates.

    Returns:
        (coeffs_x, coeffs_y): two (9,) arrays of coefficients.
    """
    gaze_features = np.asarray(gaze_features, dtype=np.float64)
    screen_points = np.asarray(screen_points, dtype=np.float64)

    if gaze_features.shape[0] < 9:
        raise ValueError(
            f"Need at least 9 calibration points for this model, got "
            f"{gaze_features.shape[0]}."
        )
    if gaze_features.shape[1] != 4:
        raise ValueError(
            f"Expected 4-dimensional gaze features, got "
            f"{gaze_features.shape[1]}-d."
        )

    A = build_design_matrix(gaze_features)
    coeffs_x, *_ = np.linalg.lstsq(A, screen_points[:, 0], rcond=None)
    coeffs_y, *_ = np.linalg.lstsq(A, screen_points[:, 1], rcond=None)
    return coeffs_x, coeffs_y


def apply_polynomial(features, coeffs_x: np.ndarray, coeffs_y: np.ndarray):
    """Map a single 4D gaze feature vector to screen coordinates (px, py)."""
    row = _design_row(features)
    return float(np.dot(row, coeffs_x)), float(np.dot(row, coeffs_y))


def save_coefficients(path: str, coeffs_x: np.ndarray, coeffs_y: np.ndarray):
    np.savez(path, coeffs_x=coeffs_x, coeffs_y=coeffs_y)


def load_coefficients(path: str):
    data = np.load(path)
    return data["coeffs_x"], data["coeffs_y"]