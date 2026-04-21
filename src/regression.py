"""Gaze-to-screen regression (horizontal only).

Predicts screen_x only. The vertical signal from iris landmarks is below
the noise floor for this setup, so screen_y is fixed to the vertical
screen center by the caller.

Model:
    screen_x = w0
             + w1*lx  + w2*rx
             + w3*yaw + w4*pitch + w5*roll
             + w6*(lx*yaw) + w7*(rx*yaw)

8 parameters. Linear in the coefficients (so it's solved by least squares)
but non-linear in the inputs via two interaction terms. The interactions
let the model express that the effect of head yaw on predicted screen
position depends on where the eye is pointing within its socket — which
is geometrically true and was the missing piece in the purely-additive
model.

Input feature vector is 7-dimensional: (lx, ly, rx, ry, yaw, pitch, roll).

Fitting method: ridge regression.
--------------------------------
With 9 calibration points and 8 parameters, ordinary least squares has
only 1 degree of freedom and overfits catastrophically. Ridge regression
adds a small penalty on coefficient magnitude, which controls variance
at the cost of a small bias. The closed-form solution is:

    w = (X^T X + lambda * I) ^ -1  X^T y

where the intercept column is NOT penalized (standard practice).

Feature standardization.
------------------------
Feature scales are very different (iris ~0.05, yaw ~0.1 rad, interaction
~0.005). Ridge regression penalizes all coefficients equally, so scale
mismatches bias the solution toward features with large numerical range.
We fix this by standardizing features to zero mean, unit variance before
fitting, and storing the mean/std so inference can apply the same
transformation. The intercept column is excluded from standardization.
"""

import numpy as np


N_FEATURES = 7          # input feature vector length (lx, ly, rx, ry, yaw, pitch, roll)
N_DESIGN_COLS = 8       # design matrix columns including intercept
RIDGE_LAMBDA = 1e-5     # regularization strength; small but non-zero


def _design_row(features: np.ndarray) -> np.ndarray:
    """Build an 8-element design row from a 7D feature vector.

    Columns: [1, lx, rx, yaw, pitch, roll, lx*yaw, rx*yaw]

    Feature indices in input: 0=lx, 1=ly, 2=rx, 3=ry, 4=yaw, 5=pitch, 6=roll.
    (ly and ry are collected but unused for horizontal prediction.)
    """
    f = np.asarray(features, dtype=np.float64).reshape(N_FEATURES)
    lx, rx = f[0], f[2]
    yaw, pitch, roll = f[4], f[5], f[6]
    return np.array([
        1.0,           # intercept
        lx,
        rx,
        yaw,
        pitch,
        roll,
        lx * yaw,      # yaw's effect scales with left-eye horizontal gaze
        rx * yaw,      # yaw's effect scales with right-eye horizontal gaze
    ], dtype=np.float64)


def build_design_matrix(feature_matrix: np.ndarray) -> np.ndarray:
    """Build an (N, 8) design matrix from an (N, 7) feature matrix."""
    feature_matrix = np.asarray(feature_matrix, dtype=np.float64)
    return np.vstack([_design_row(row) for row in feature_matrix])


def _standardize_columns(A: np.ndarray):
    """Standardize all columns of A except the first (intercept).

    Returns the standardized matrix and the (mean, std) arrays needed to
    transform future rows. Columns with zero variance are left unchanged
    and their std is reported as 1 so inference doesn't divide by zero.
    """
    A = A.copy()
    mean = np.zeros(A.shape[1], dtype=np.float64)
    std = np.ones(A.shape[1], dtype=np.float64)

    # Skip column 0 (the intercept) — always 1.0, must stay 1.0.
    for j in range(1, A.shape[1]):
        mu = A[:, j].mean()
        sigma = A[:, j].std(ddof=0)
        mean[j] = mu
        if sigma > 1e-12:
            std[j] = sigma
            A[:, j] = (A[:, j] - mu) / sigma
        else:
            # Constant column — cannot standardize, leave centered only.
            A[:, j] = A[:, j] - mu
    return A, mean, std


def _apply_standardization(row: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply the training-time standardization to a single design row."""
    out = row.copy()
    out[1:] = (row[1:] - mean[1:]) / std[1:]
    return out


def fit_ridge(gaze_features: np.ndarray,
              screen_points: np.ndarray,
              lam: float = RIDGE_LAMBDA):
    """Fit the gaze-to-screen_x mapping with ridge regression.

    Args:
        gaze_features: (N, 7) array — per-point feature vectors.
        screen_points: (N, 2) array of target pixel coordinates; only col 0 used.
        lam: ridge regularization strength. Small but > 0.

    Returns:
        A dict with keys:
            'coeffs_x' — (8,) fitted coefficients (in standardized space)
            'feature_mean' — (8,) column means used to standardize
            'feature_std'  — (8,) column stds used to standardize
        This whole dict must be saved and passed to apply_ridge at inference.
    """
    gaze_features = np.asarray(gaze_features, dtype=np.float64)
    screen_points = np.asarray(screen_points, dtype=np.float64)

    if gaze_features.shape[0] < N_DESIGN_COLS:
        raise ValueError(
            f"Need at least {N_DESIGN_COLS} calibration points, got "
            f"{gaze_features.shape[0]}."
        )
    if gaze_features.shape[1] != N_FEATURES:
        raise ValueError(
            f"Expected {N_FEATURES}-dimensional features, got "
            f"{gaze_features.shape[1]}-d."
        )

    A = build_design_matrix(gaze_features)
    A_std, mean, std = _standardize_columns(A)
    y = screen_points[:, 0]

    # Ridge: (A^T A + lam * I) w = A^T y, but do not penalize intercept.
    # This is done by setting the (0, 0) entry of the penalty matrix to 0.
    penalty = lam * np.eye(A_std.shape[1])
    penalty[0, 0] = 0.0

    gram = A_std.T @ A_std + penalty
    rhs = A_std.T @ y
    coeffs = np.linalg.solve(gram, rhs)

    return {
        'coeffs_x': coeffs,
        'feature_mean': mean,
        'feature_std': std,
    }


def apply_ridge(features, model: dict) -> float:
    """Map a single 7D feature vector to a screen x coordinate."""
    row = _design_row(features)
    row_std = _apply_standardization(row, model['feature_mean'], model['feature_std'])
    return float(row_std @ model['coeffs_x'])


def save_model(path: str, model: dict):
    """Save a fitted model (coeffs + standardization parameters)."""
    np.savez(path,
             coeffs_x=model['coeffs_x'],
             feature_mean=model['feature_mean'],
             feature_std=model['feature_std'])


def load_model(path: str) -> dict:
    """Load a fitted model saved by save_model."""
    data = np.load(path)
    return {
        'coeffs_x': data['coeffs_x'],
        'feature_mean': data['feature_mean'],
        'feature_std': data['feature_std'],
    }


# Backward-compatible aliases so existing call sites don't break.
# The new API uses a dict model, not just coefficients.
fit_polynomial = fit_ridge
apply_polynomial = apply_ridge
save_coefficients = save_model
load_coefficients = load_model