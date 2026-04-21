"""MediaPipe landmark extraction and head pose estimation.

get_iris_positions returns both the iris/eye landmarks (as before) and
the head pose angles (yaw, pitch, roll) in radians, extracted from
MediaPipe's facial transformation matrix. Having everything come from a
single detection call per frame keeps compute down and guarantees that
the iris features and pose features describe the same moment.
"""

import cv2
import mediapipe as mp
import numpy as np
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
# Person's LEFT eye (appears on RIGHT side of image)
LEFT_IRIS = [474, 475, 476, 477]
LEFT_CORNER = (263, 362)
LEFT_TOP = 386       # left eye upper lid
LEFT_BOTTOM = 374    # left eye lower lid

# Person's RIGHT eye (appears on LEFT side of image)
RIGHT_IRIS = [469, 470, 471, 472]
RIGHT_CORNER = (33, 133)
RIGHT_TOP = 159      # right eye upper lid
RIGHT_BOTTOM = 145   # right eye lower lid


def make_landmarker():
    base_opts = python.BaseOptions(model_asset_path=MODEL_PATH)
    opts = vision.FaceLandmarkerOptions(
        base_options=base_opts,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=True,   # required for head pose
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(opts)


def _extract_euler_angles(R3x3):
    """Extract (yaw, pitch, roll) in radians from a 3x3 rotation matrix.

    Conventions used by MediaPipe's face transformation matrix:
      - yaw:   rotation around vertical axis   (head shaking "no")
      - pitch: rotation around horizontal axis (head nodding "yes")
      - roll:  rotation around forward axis    (head tilting sideways)

    Gimbal lock (pitch near ±90°) is not handled — the user is seated at
    a webcam and will never hit it.
    """
    R = R3x3
    yaw   = float(np.arctan2(-R[2, 0], np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)))
    pitch = float(np.arctan2(R[2, 1], R[2, 2]))
    roll  = float(np.arctan2(R[1, 0], R[0, 0]))
    return yaw, pitch, roll


def get_iris_positions(frame, landmarker):
    """Run MediaPipe on a frame and return iris/eye landmarks + head pose.

    Returns a 13-tuple:
        (left_iris, right_iris,
         lcL, rcL, lcR, rcR,
         topL, botL, topR, botR,
         yaw, pitch, roll)

    All Nones if no face is detected.
    """
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        return (None,) * 13

    lm = result.face_landmarks[0]

    left_iris = [(lm[i].x, lm[i].y) for i in LEFT_IRIS]
    right_iris = [(lm[i].x, lm[i].y) for i in RIGHT_IRIS]

    left_centre = (int(sum(p[0] for p in left_iris) / 4 * w),
                   int(sum(p[1] for p in left_iris) / 4 * h))
    right_centre = (int(sum(p[0] for p in right_iris) / 4 * w),
                    int(sum(p[1] for p in right_iris) / 4 * h))

    left_corner_L = (int(lm[LEFT_CORNER[0]].x * w), int(lm[LEFT_CORNER[0]].y * h))
    right_corner_L = (int(lm[LEFT_CORNER[1]].x * w), int(lm[LEFT_CORNER[1]].y * h))
    left_corner_R = (int(lm[RIGHT_CORNER[0]].x * w), int(lm[RIGHT_CORNER[0]].y * h))
    right_corner_R = (int(lm[RIGHT_CORNER[1]].x * w), int(lm[RIGHT_CORNER[1]].y * h))

    top_L = (int(lm[LEFT_TOP].x * w), int(lm[LEFT_TOP].y * h))
    bot_L = (int(lm[LEFT_BOTTOM].x * w), int(lm[LEFT_BOTTOM].y * h))
    top_R = (int(lm[RIGHT_TOP].x * w), int(lm[RIGHT_TOP].y * h))
    bot_R = (int(lm[RIGHT_BOTTOM].x * w), int(lm[RIGHT_BOTTOM].y * h))

    # Head pose from the face transformation matrix, if available.
    yaw, pitch, roll = None, None, None
    if result.facial_transformation_matrixes:
        M = result.facial_transformation_matrixes[0]
        yaw, pitch, roll = _extract_euler_angles(M[:3, :3])

    return (left_centre, right_centre,
            left_corner_L, right_corner_L, left_corner_R, right_corner_R,
            top_L, bot_L, top_R, bot_R,
            yaw, pitch, roll)