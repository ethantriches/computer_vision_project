"""Gaze feature sets computed from raw MediaPipe landmarks.

The same code is used offline (recordings made with `data_gathering`, format_version 2, which store
the raw landmarks) and live, so a feature set has exactly one definition.

All sets give the same 7D layout (lx, ly, rx, ry, yaw, pitch, roll), so the models, filters and file
formats do not change. They differ only in how the iris offset is measured:

    v1  original. x: iris minus the corner midpoint; y: iris minus the midpoint of one upper-lid and one
        lower-lid landmark. The lids follow the eyeball, so this vertical reference moves with the gaze
        and cancels most of the vertical signal (measured: it keeps about 7% of it).
    v2  y: iris minus the corner midpoint (image vertical). The eye corners do not move with gaze.
    v3  like v2, but y is measured along the normal of the line through the two eye corners, so a head
        roll does not leak into the vertical offset.

Offsets are divided by the inter-ocular distance, as before.
"""

import numpy as np

from src.landmarks import (
    LEFT_IRIS, LEFT_CORNER, LEFT_TOP, LEFT_BOTTOM,
    RIGHT_IRIS, RIGHT_CORNER, RIGHT_TOP, RIGHT_BOTTOM,
)
from src.filters import MultiOneEuroFilter

FEATURE_SETS = {
    "v1": "iris offset from the eyelid midpoint (vertical) and the corner midpoint (horizontal)",
    "v2": "vertical offset from the eye-corner line",
    "v3": "vertical offset along the normal of the eye-corner line (roll-compensated)",
}
DEFAULT_FEATURE_SET = "v1"
FEATURE_DIM = 7
COLLECT_FILTER = dict(freq=30.0, mincutoff=1.0, beta=0.007)   # same as DataGathering.COLLECT_BETA


def _eye_geometry(xy, iris, corners, top, bottom):
    c0, c1 = xy[:, corners[0]], xy[:, corners[1]]
    return {
        "iris": xy[:, iris].mean(axis=1), "c0": c0, "c1": c1, "centre": (c0 + c1) / 2,
        "top": xy[:, top], "bottom": xy[:, bottom],
    }


def features_from_landmarks(raw_landmarks, frame_size, pose, feature_set=DEFAULT_FEATURE_SET):
    """(N, 478, 3) normalised landmarks + (N, 3) yaw/pitch/roll -> (N, 7) features.

    Rows with a closed eye (the same rule as `gaze._iris_offset`) or a degenerate face are NaN.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {list(FEATURE_SETS)}, got {feature_set!r}.")
    landmarks = np.asarray(raw_landmarks, dtype=np.float64)
    if landmarks.ndim == 2:
        landmarks = landmarks[None]
    pose = np.asarray(pose, dtype=np.float64).reshape(len(landmarks), 3)
    xy = landmarks[:, :, :2] * np.asarray(frame_size, dtype=np.float64)   # pixels

    left = _eye_geometry(xy, LEFT_IRIS, LEFT_CORNER, LEFT_TOP, LEFT_BOTTOM)
    right = _eye_geometry(xy, RIGHT_IRIS, RIGHT_CORNER, RIGHT_TOP, RIGHT_BOTTOM)
    inter_ocular = np.hypot(*(left["centre"] - right["centre"]).T)

    valid = inter_ocular >= 1e-3
    offsets = []
    for eye in (left, right):
        width = np.abs(eye["c1"][:, 0] - eye["c0"][:, 0])
        height = np.abs(eye["bottom"][:, 1] - eye["top"][:, 1])
        valid &= (width > 0) & (height >= width * 0.15)          # open eye

        delta = eye["iris"] - eye["centre"]                       # iris minus corner midpoint
        offset_x = delta[:, 0]
        if feature_set == "v1":
            offset_y = eye["iris"][:, 1] - (eye["top"][:, 1] + eye["bottom"][:, 1]) / 2
        elif feature_set == "v2":
            offset_y = delta[:, 1]
        else:   # v3: component of the offset along the normal of the corner line (pointing down)
            axis = eye["c1"] - eye["c0"]
            axis = np.where(axis[:, :1] < 0, -axis, axis)         # make it point to image-right
            axis = axis / np.maximum(np.hypot(*axis.T), 1e-9)[:, None]
            offset_y = delta[:, 0] * (-axis[:, 1]) + delta[:, 1] * axis[:, 0]
        offsets.append((offset_x, offset_y))

    scale = np.where(valid, inter_ocular, np.nan)
    (lx, ly), (rx, ry) = offsets
    features = np.column_stack([lx / scale, ly / scale, rx / scale, ry / scale, pose])
    features[~valid] = np.nan
    return features


def features_from_face(face, feature_set=DEFAULT_FEATURE_SET):
    """Live helper: `Landmarks.detect` dict -> 7D vector, or None (no face / closed eye)."""
    if face is None:
        return None
    vector = features_from_landmarks(
        face["raw_landmarks"], face["frame_size"], [[face["yaw"], face["pitch"], face["roll"]]], feature_set)[0]
    return None if np.isnan(vector).any() else vector


def filter_per_point(features, point_idxs, timestamps):
    """Offline copy of the filtering done while recording: one OneEuroFilter state per point.

    The frames of a recording are ordered point by point; the filter restarts at every point, as
    `DataGathering` resets it between points. (The settle frames that warmed the filter up while
    recording were not stored, so the first frames of a point differ a little from the stored values.)
    """
    filtered = np.empty_like(features, dtype=np.float64)
    smoother = MultiOneEuroFilter(n=features.shape[1], **COLLECT_FILTER)
    previous = None
    for row, (point, stamp) in enumerate(zip(point_idxs, timestamps)):
        if point != previous:
            smoother.reset()
            previous = point
        filtered[row] = smoother(features[row], timestamp=float(stamp))
    return filtered
