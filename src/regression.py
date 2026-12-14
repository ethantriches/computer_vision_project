"""Gaze-to-screen regression (2D).

X and Y axes are fitted with separate design matrices because their signal
sources are fundamentally different:

    X model  →  (1, lx, rx, mean_x, yaw, lx·rx)        6 params
    Y model  →  (1, ry, pitch, pitch²)                  4 params

X axis
* lx and rx individually lets the model pick up on small eye-direction
  asymmetries; mean_x provides a low-variance, low-noise anchor.
* yaw is the dominant horizontal head-rotation correlate.
* lx·rx interaction amplifies the common-mode gaze signal relative to
  uncorrelated per-eye landmark jitter.

Y axis — driven by diagnostics on this hardware setup
* ly (left iris vertical) std ≈ 0.003, essentially constant across the full
  screen height; including it only adds a noise parameter.
* ry (right iris vertical) std ≈ 0.003, corr≈+0.30 with screen_y — weak
  but genuine; kept as a pure-iris anchor.
* pitch is the primary Y signal (corr≈+0.77). It is the only feature with
  real discriminating power for the vertical axis at this distance.
* pitch² captures the tan-projection nonlinearity across the ~28° vertical
  visual angle. Without it the linear model over-predicts the extremes.
* yaw is deliberately excluded: it spuriously correlated with Y due to the
  scan-order artifact (row-by-row collection caused yaw drift to track row
  index). Randomising calibration order removes this artifact.
* roll excluded — projects equally onto both axes, adds parameters without
  improving generalisation.
* 4 parameters with 25 calibration points = 21 DOF: well-determined.

A moderate ridge penalty (default 1e-3) keeps the solve stable when head-pose
columns have low variance. The gain-correction step absorbs any residual
systematic compression or offset.
"""

import numpy as np


# --- Design rows -----------------------------------------------------------

def _design_row_x(features):
    """6-element design row for the X axis."""
    f = np.asarray(features, dtype=np.float64).reshape(7)
    lx, _ly, rx, _ry, yaw, _pitch, _roll = f
    mean_x = (lx + rx) / 2.0
    return np.array([1.0, lx, rx, mean_x, yaw, lx * rx])


def _design_row_y(features):
    """4-element design row for the Y axis.

    Only pitch, pitch² and ry are used — ly has essentially zero vertical
    variance on this setup (std ≈ 0.003, 7× smaller than lx).
    """
    f = np.asarray(features, dtype=np.float64).reshape(7)
    _lx, _ly, _rx, ry, _yaw, pitch, _roll = f
    return np.array([1.0, ry, pitch, pitch ** 2])


def build_design_matrices(feature_matrix):
    """Return (Ax shape (N,6), Ay shape (N,4)) from an (N,7) feature matrix."""
    F = np.asarray(feature_matrix, dtype=np.float64)
    Ax = np.vstack([_design_row_x(row) for row in F])
    Ay = np.vstack([_design_row_y(row) for row in F])
    return Ax, Ay


# --- Diagnostics -----------------------------------------------------------

def print_feature_diagnostics(feature_matrix, screen_points):
    """Print per-feature variance and per-feature correlation with targets.

    Helpful for understanding which features drive each axis, and for
    diagnosing near-constant columns (a sign of head-still calibration).
    """
    F = np.asarray(feature_matrix, dtype=np.float64)
    T = np.asarray(screen_points, dtype=np.float64)
    names = ["lx", "ly", "rx", "ry", "yaw", "pitch", "roll"]
    print("\n── Feature diagnostics ──────────────────────────────")
    print(f"{'feature':>8}  {'std':>8}  {'corr→X':>8}  {'corr→Y':>8}")
    for i, name in enumerate(names):
        col = F[:, i]
        std = float(np.std(col))
        cx = float(np.corrcoef(col, T[:, 0])[0, 1]) if std > 1e-9 else float("nan")
        cy = float(np.corrcoef(col, T[:, 1])[0, 1]) if std > 1e-9 else float("nan")
        flag = "  ← LOW VARIANCE" if std < 1e-4 else ""
        print(f"{name:>8}  {std:>8.5f}  {cx:>+8.3f}  {cy:>+8.3f}{flag}")
    print("─────────────────────────────────────────────────────\n")


# --- Solver ----------------------------------------------------------------

def _ridge_solve(A, b, ridge):
    if ridge <= 0.0:
        w, *_ = np.linalg.lstsq(A, b, rcond=None)
        return w
    n = A.shape[1]
    reg = ridge * np.eye(n)
    reg[0, 0] = 0.0
    return np.linalg.solve(A.T @ A + reg, A.T @ b)


# --- Public API ------------------------------------------------------------

def fit_polynomial(gaze_features, screen_points, ridge=1e-3):
    """Fit gaze -> (screen_x, screen_y) with per-axis design matrices.

    Returns a dict with:
        coeffs_x, coeffs_y  : (6,) weight vectors
        gain_x, gain_y      : (slope, intercept) linear gain corrections
                              applied at inference time so predictions span
                              the full screen range.
    """
    F = np.asarray(gaze_features, dtype=np.float64)
    T = np.asarray(screen_points, dtype=np.float64)

    if F.shape[0] < 3:
        raise ValueError(f"Need ≥ 3 calibration points, got {F.shape[0]}.")
    if F.shape[1] != 7:
        raise ValueError(f"Expected 7-dim features, got {F.shape[1]}-dim.")

    Ax, Ay = build_design_matrices(F)
    coeffs_x = _ridge_solve(Ax, T[:, 0], ridge)
    coeffs_y = _ridge_solve(Ay, T[:, 1], ridge)

    # --- gain correction ---------------------------------------------------
    # Fit a 1-D linear map  screen ≈ slope * raw_pred + intercept
    # from raw predictions back to targets. This absorbs any systematic
    # compression (the slope≈0.5 problem).
    raw_px = Ax @ coeffs_x
    raw_py = Ay @ coeffs_y
    gain_x = np.polyfit(raw_px, T[:, 0], 1)   # [slope, intercept]
    gain_y = np.polyfit(raw_py, T[:, 1], 1)

    return {
        "coeffs_x": coeffs_x,
        "coeffs_y": coeffs_y,
        "gain_x":   gain_x,
        "gain_y":   gain_y,
    }


def apply_polynomial(features, model):
    """Map a 7D feature vector to a gain-corrected (screen_x, screen_y)."""
    row_x = _design_row_x(features)
    row_y = _design_row_y(features)
    raw_x = float(np.dot(row_x, model["coeffs_x"]))
    raw_y = float(np.dot(row_y, model["coeffs_y"]))
    sx, ix = model["gain_x"]
    sy, iy = model["gain_y"]
    return float(sx * raw_x + ix), float(sy * raw_y + iy)


def save_coefficients(path, model):
    """Save the full model dict to an .npz file."""
    np.savez(
        path,
        coeffs_x=model["coeffs_x"],
        coeffs_y=model["coeffs_y"],
        gain_x=model["gain_x"],
        gain_y=model["gain_y"],
    )


def load_coefficients(path):
    """Load a model dict. Raises KeyError for old 1-D calibration files."""
    data = np.load(path)
    if "coeffs_y" not in data.files:
        raise KeyError(
            f"{path} is from the old 1D model. Re-run `python -m src.calibration`."
        )
    gain_x = data["gain_x"] if "gain_x" in data.files else np.array([1.0, 0.0])
    gain_y = data["gain_y"] if "gain_y" in data.files else np.array([1.0, 0.0])
    return {
        "coeffs_x": data["coeffs_x"],
        "coeffs_y": data["coeffs_y"],
        "gain_x":   gain_x,
        "gain_y":   gain_y,
    }