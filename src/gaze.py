"""Gaze feature extraction.

Produces a 7-dimensional feature vector:

    (lx, ly, rx, ry, yaw, pitch, roll)

where (lx, ly) and (rx, ry) are the per-eye iris offsets normalised by the
inter-ocular distance, and (yaw, pitch, roll) are the head pose angles in
radians from MediaPipe's facial transformation matrix.

Using inter-ocular distance (between eye centres) as the normaliser is more
stable than per-eye width because landmark jitter becomes a smaller fraction
of the reference, and it is naturally invariant to how close the user sits
from the camera.
"""

import cv2
import numpy as np


FEATURE_DIM = 7  # lx, ly, rx, ry, yaw, pitch, roll


def _iris_offset(iris_center, eye_left_corner, eye_right_corner, eye_top, eye_bottom):
    """Raw-pixel iris offset from eye centre. None if eye is closed."""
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
    yaw=0.0, pitch=0.0, roll=0.0,
):
    """Return a 7-vector (lx, ly, rx, ry, yaw, pitch, roll) or None.

    Iris components are normalised by inter-ocular distance and typically
    fall in ~[-0.05, +0.05]. Head pose angles are in radians.
    """
    off_L = _iris_offset(left_iris, left_corner_L, right_corner_L, top_L, bot_L)
    off_R = _iris_offset(right_iris, left_corner_R, right_corner_R, top_R, bot_R)
    if off_L is None or off_R is None:
        return None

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
    return np.array([lx, ly, rx, ry, yaw, pitch, roll], dtype=np.float64)


def extract_gaze_features_from_dict(face_data):
    """Convenience: build a 7D feature vector straight from `get_face_data`'s dict."""
    if face_data is None:
        return None
    return extract_gaze_features(
        face_data["left_iris"], face_data["right_iris"],
        face_data["lcL"], face_data["rcL"], face_data["lcR"], face_data["rcR"],
        face_data["topL"], face_data["botL"], face_data["topR"], face_data["botR"],
        face_data["yaw"], face_data["pitch"], face_data["roll"],
    )


# --- Kept for backward compatibility with debug arrow drawing ---
def normalise_iris(iris_center, eye_left_corner, eye_right_corner, eye_top, eye_bottom):
    """Legacy per-eye normalisation, kept for debug visualisation only."""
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

def draw_debug_overlay(frame, face, length=50):
    """Draw iris direction arrows and head pose text on the webcam frame."""
    if face is None:
        return
    norm_L = normalise_iris(face["left_iris"], face["lcL"], face["rcL"],
                            face["topL"], face["botL"])
    norm_R = normalise_iris(face["right_iris"], face["lcR"], face["rcR"],
                            face["topR"], face["botR"])
    if norm_L is None or norm_R is None:
        return
    for iris_pt, norm in ((face["left_iris"], norm_L),
                          (face["right_iris"], norm_R)):
        yaw_ang = calculate_yaw(norm[0])
        pitch_ang = calculate_pitch(norm[1])
        start = (int(round(iris_pt[0])), int(round(iris_pt[1])))   # landmarks are sub-pixel floats
        end = (int(iris_pt[0] + length * np.sin(yaw_ang)),
               int(iris_pt[1] - length * np.sin(pitch_ang)))
        cv2.arrowedLine(frame, start, end, (0, 0, 255), 2)
        cv2.circle(frame, start, 5, (0, 255, 0), -1)
    cv2.putText(
        frame,
        f"yaw={np.degrees(face['yaw']):+.1f} "
        f"pitch={np.degrees(face['pitch']):+.1f} "
        f"roll={np.degrees(face['roll']):+.1f}",
        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
    )
