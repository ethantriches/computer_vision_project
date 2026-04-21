"""Face landmark extraction + head pose from MediaPipe FaceLandmarker.

The landmarker is configured with `output_facial_transformation_matrixes=True`
so we can recover the 4x4 canonical-face -> camera transform. From the 3x3
rotation block we extract yaw, pitch, roll in radians using the XYZ intrinsic
(Tait-Bryan) convention:

    pitch  = rotation around X (nod: looking up is negative if using standard
             image-coordinate Y-down, positive if Y-up — see below)
    yaw    = rotation around Y (shake: looking right is positive)
    roll   = rotation around Z (tilt: clockwise from viewer)

MediaPipe's canonical face coordinate frame is Y-up, so a user looking up
produces a positive pitch. Because we flip the frame horizontally in the
main loop (cv2.flip(frame, 1)) to match screen coordinates, the sign of yaw
is inverted relative to the unflipped case; we DO NOT flip the transformation
matrix here — the flip changes pixel positions but MediaPipe still sees the
flipped image and produces a pose relative to that flipped view, so downstream
it is self-consistent as long as calibration and inference use the same flip.
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os

MODEL_PATH = "face_landmarker.task"

# Download model if not present
if not os.path.exists(MODEL_PATH):
    print("Downloading face landmarker model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        MODEL_PATH,
    )
    print("Done.")

# Iris indices
# Person's LEFT eye (appears on RIGHT side of image after flip)
LEFT_IRIS = [474, 475, 476, 477]
LEFT_CORNER = (263, 362)
LEFT_TOP = 386
LEFT_BOTTOM = 374

# Person's RIGHT eye (appears on LEFT side of image after flip)
RIGHT_IRIS = [469, 470, 471, 472]
RIGHT_CORNER = (33, 133)
RIGHT_TOP = 159
RIGHT_BOTTOM = 145


def make_landmarker():
    """Create a FaceLandmarker that also outputs facial transformation matrices."""
    base_opts = python.BaseOptions(model_asset_path=MODEL_PATH)
    opts = vision.FaceLandmarkerOptions(
        base_options=base_opts,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=True,  # enable pose matrix
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(opts)


def extract_head_pose(transformation_matrix):
    """Return (yaw, pitch, roll) in radians from a 4x4 face transform matrix.

    Uses the XYZ intrinsic (Tait-Bryan) decomposition with gimbal-lock guard.
    Returns (0.0, 0.0, 0.0) if the matrix is None or degenerate.
    """
    if transformation_matrix is None:
        return 0.0, 0.0, 0.0

    R = np.asarray(transformation_matrix, dtype=np.float64)[:3, :3]

    # Guard against gimbal lock near +/- 90 deg pitch
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = np.arctan2(R[2, 1], R[2, 2])
        yaw   = np.arctan2(-R[2, 0], sy)
        roll  = np.arctan2(R[1, 0], R[0, 0])
    else:
        pitch = np.arctan2(-R[1, 2], R[1, 1])
        yaw   = np.arctan2(-R[2, 0], sy)
        roll  = 0.0

    return float(yaw), float(pitch), float(roll)


def get_face_data(frame, landmarker):
    """Extract everything we need from one frame: iris, eye refs, head pose.

    Returns a dict with keys:
        left_iris, right_iris     : (x, y) pixel tuples (iris centres)
        lcL, rcL, lcR, rcR        : eye corner pixel tuples
        topL, botL, topR, botR    : upper/lower lid pixel tuples
        yaw, pitch, roll          : head pose in radians (floats)

    Returns None if no face was detected.
    """
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        return None

    lm = result.face_landmarks[0]

    left_iris_norm = [(lm[i].x, lm[i].y) for i in LEFT_IRIS]
    right_iris_norm = [(lm[i].x, lm[i].y) for i in RIGHT_IRIS]

    left_centre = (int(sum(p[0] for p in left_iris_norm) / 4 * w),
                   int(sum(p[1] for p in left_iris_norm) / 4 * h))
    right_centre = (int(sum(p[0] for p in right_iris_norm) / 4 * w),
                    int(sum(p[1] for p in right_iris_norm) / 4 * h))

    lcL = (int(lm[LEFT_CORNER[0]].x * w), int(lm[LEFT_CORNER[0]].y * h))
    rcL = (int(lm[LEFT_CORNER[1]].x * w), int(lm[LEFT_CORNER[1]].y * h))
    lcR = (int(lm[RIGHT_CORNER[0]].x * w), int(lm[RIGHT_CORNER[0]].y * h))
    rcR = (int(lm[RIGHT_CORNER[1]].x * w), int(lm[RIGHT_CORNER[1]].y * h))

    topL = (int(lm[LEFT_TOP].x * w), int(lm[LEFT_TOP].y * h))
    botL = (int(lm[LEFT_BOTTOM].x * w), int(lm[LEFT_BOTTOM].y * h))
    topR = (int(lm[RIGHT_TOP].x * w), int(lm[RIGHT_TOP].y * h))
    botR = (int(lm[RIGHT_BOTTOM].x * w), int(lm[RIGHT_BOTTOM].y * h))

    # Head pose from the 4x4 transformation matrix
    transform = None
    if result.facial_transformation_matrixes:
        transform = result.facial_transformation_matrixes[0]
    yaw, pitch, roll = extract_head_pose(transform)

    return {
        "left_iris":  left_centre,
        "right_iris": right_centre,
        "lcL": lcL, "rcL": rcL, "lcR": lcR, "rcR": rcR,
        "topL": topL, "botL": botL, "topR": topR, "botR": botR,
        "yaw": yaw, "pitch": pitch, "roll": roll,
    }


def get_iris_positions(frame, landmarker):
    """Backward-compatible wrapper returning the 10-tuple the old API used.

    Prefer `get_face_data` in new code — it also returns head pose.
    """
    data = get_face_data(frame, landmarker)
    if data is None:
        return (None,) * 10
    return (data["left_iris"], data["right_iris"],
            data["lcL"], data["rcL"], data["lcR"], data["rcR"],
            data["topL"], data["botL"], data["topR"], data["botR"])