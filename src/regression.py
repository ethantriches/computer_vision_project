"""Gaze-to-screen regression (2D).

Predicts BOTH screen_x and screen_y from a 7-dim feature vector:

    f = (lx, ly, rx, ry, yaw, pitch, roll)

Design matrix row:  [1, lx, ly, rx, ry, yaw, pitch, roll]   -> 8 parameters.

With 9 calibration points and 8 parameters per axis, the system is only
just over-determined (1 DOF). In practice pose angles vary very little
during a still-head calibration, which makes their columns near-constant
and the normal matrix ill-conditioned. Two mitigations are offered:

  * use more calibration points (e.g. a 5x5 grid = 25 points);
  * pass `ridge > 0` to fit_polynomial() for a small Tikhonov penalty.

The second dimension (screen_y) used to be clamped to the screen centre
because iris-only features lacked vertical signal. With head pose added,
pitch gives the Y regression something to anchor on, and we can now
predict screen_y meaningfully.
"""

import numpy as np


N_PARAMS = 8  # 1 + 7


def _design_row(features):
    """Build an 8-element design row from a 7D feature vector."""
    f = np.asarray(features, dtype=np.float64).reshape(7)
    return np.array([1.0, f[0], f[1], f[2], f[3], f[4], f[5], f[6]])


def build_design_matrix(feature_matrix):
    """Build an (N, 8) design matrix from an (N, 7) feature matrix."""
    feature_matrix = np.asarray(feature_matrix, dtype=np.float64)
    return np.vstack([_design_row(row) for row in feature_matrix])


def _ridge_solve(A, b, ridge):
    """Solve (A^T A + ridge * I) w = A^T b. No penalty on the bias term."""
    if ridge <= 0.0:
        w, *_ = np.linalg.lstsq(A, b, rcond=None)
        return w
    n = A.shape[1]
    reg = ridge * np.eye(n)
    reg[0, 0] = 0.0  # don't regularise the bias
    w = np.linalg.solve(A.T @ A + reg, A.T @ b)
    return w


def fit_polynomial(gaze_features, screen_points, ridge=0.0):
    """Fit gaze -> (screen_x, screen_y).

    Args:
        gaze_features: (N, 7) array, rows = (lx, ly, rx, ry, yaw, pitch, roll).
        screen_points: (N, 2) array of target pixel coords.
        ridge:          non-negative Tikhonov penalty. 0.0 = plain lstsq.

    Returns:
        (coeffs_x, coeffs_y): two (8,) arrays.
    """
    gaze_features = np.asarray(gaze_features, dtype=np.float64)
    screen_points = np.asarray(screen_points, dtype=np.float64)

    if gaze_features.shape[0] < 3:
        raise ValueError(
            f"Need at least 3 calibration points, got {gaze_features.shape[0]}."
        )
    if gaze_features.shape[1] != 7:
        raise ValueError(
            f"Expected 7-dim gaze features, got {gaze_features.shape[1]}-dim."
        )
    if screen_points.shape[1] < 2:
        raise ValueError("screen_points must have two columns (x, y).")

    A = build_design_matrix(gaze_features)
    coeffs_x = _ridge_solve(A, screen_points[:, 0], ridge)
    coeffs_y = _ridge_solve(A, screen_points[:, 1], ridge)
    return coeffs_x, coeffs_y


def apply_polynomial(features, coeffs_x, coeffs_y):
    """Map a 7D feature vector to a (screen_x, screen_y) pixel pair."""
    row = _design_row(features)
    return float(np.dot(row, coeffs_x)), float(np.dot(row, coeffs_y))


def save_coefficients(path, coeffs_x, coeffs_y):
    """Persist both axes' coefficients to a single .npz file."""
    np.savez(path, coeffs_x=coeffs_x, coeffs_y=coeffs_y)


def load_coefficients(path):
    """Load (coeffs_x, coeffs_y). Raises KeyError if the file is from the old
    1D calibration; re-run calibration after upgrading."""
    data = np.load(path)
    if "coeffs_y" not in data.files:
        raise KeyError(
            f"{path} contains only coeffs_x — it was produced by the old "
            "1D model. Re-run `python -m src.calibration`."
        )
    return data["coeffs_x"], data["coeffs_y"]