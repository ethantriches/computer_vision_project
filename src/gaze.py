"""Gaze feature extraction.

Key design: iris offset is normalized against the INTER-OCULAR distance
(distance between the two eye centers), not the individual eye's width. The
inter-ocular distance is:

    - much larger than a single eye's width, so landmark jitter is a smaller
      fraction of the reference -> more stable features;
    - a natural scale invariant to how close the user is to the camera.

We also return a 4-dimensional feature (left_x, left_y, right_x, right_y)
rather than averaging the two eyes, so the regression has more information
about small asymmetries between the eyes.
"""

import numpy as np


def _iris_offset(iris_center, eye_left_corner, eye_right_corner, eye_top, eye_bottom):
    """Offset of iris from eye center, in raw pixels. Returns None if eye closed."""
    eye_width = abs(eye_right_corner[0] - eye_left_corner[0])
    eye_height = abs(eye_bottom[1] - eye_top[1])

    if eye_width == 0 or eye_height < eye_width * 0.15:
        return None  # eye closed / not visible

    cx = (eye_left_corner[0] + eye_right_corner[0]) / 2
    cy = (eye_top[1] + eye_bottom[1]) / 2
    return (iris_center[0] - cx, iris_center[1] - cy)


def extract_gaze_features(
    left_iris, right_iris,
    left_corner_L, right_corner_L, left_corner_R, right_corner_R,
    top_L, bot_L, top_R, bot_R,
):
    """Return a 4-vector (lx, ly, rx, ry) of normalized iris offsets, or None.

    Each component is iris offset from its eye center, divided by the
    inter-ocular distance. Values typically fall in ~[-0.05, +0.05].
    """
    off_L = _iris_offset(left_iris, left_corner_L, right_corner_L, top_L, bot_L)
    off_R = _iris_offset(right_iris, left_corner_R, right_corner_R, top_R, bot_R)
    if off_L is None or off_R is None:
        return None

    # Inter-ocular distance: between the centers of the two eyes.
    left_eye_center_x = (left_corner_L[0] + right_corner_L[0]) / 2
    left_eye_center_y = (left_corner_L[1] + right_corner_L[1]) / 2
    right_eye_center_x = (left_corner_R[0] + right_corner_R[0]) / 2
    right_eye_center_y = (left_corner_R[1] + right_corner_R[1]) / 2

    inter_ocular = float(np.hypot(
        left_eye_center_x - right_eye_center_x,
        left_eye_center_y - right_eye_center_y,
    ))
    if inter_ocular < 1e-3:
        return None

    lx = off_L[0] / inter_ocular
    ly = off_L[1] / inter_ocular
    rx = off_R[0] / inter_ocular
    ry = off_R[1] / inter_ocular
    return np.array([lx, ly, rx, ry], dtype=np.float64)


# --- Kept for backward compatibility with debug arrows ---
def normalise_iris(iris_center, eye_left_corner, eye_right_corner, eye_top, eye_bottom):
    """Legacy per-eye normalization, kept for debug visualization only."""
    off = _iris_offset(iris_center, eye_left_corner, eye_right_corner, eye_top, eye_bottom)
    if off is None:
        return None
    eye_width = abs(eye_right_corner[0] - eye_left_corner[0])
    eye_height = abs(eye_bottom[1] - eye_top[1])
    return (off[0] / (eye_width / 2), off[1] / (eye_height / 2))


def calculate_pitch(norm_y: float) -> float:
    return float(np.arcsin(np.clip(-norm_y, -1.0, 1.0)))


def calculate_yaw(norm_x: float) -> float:
    return float(np.arcsin(np.clip(norm_x, -1.0, 1.0)))