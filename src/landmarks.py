"""Face landmark extraction + head pose from MediaPipe FaceLandmarker.

The landmarker is configured with `output_facial_transformation_matrixes=True`
so we can recover the 4x4 canonical-face -> camera transform. From the 3x3
rotation block we extract yaw, pitch, roll in radians using the XYZ intrinsic
(Tait-Bryan) convention:

    pitch  = rotation around X (nod)
    yaw    = rotation around Y (shake: looking right is positive)
    roll   = rotation around Z (tilt: clockwise from viewer)

Callers flip the frame horizontally (cv2.flip(frame, 1)) before detection to
match screen coordinates. The transformation matrix is NOT flipped: MediaPipe
sees the flipped image and reports pose relative to that view, so downstream
it is self-consistent as long as calibration and inference use the same flip.
"""

import os
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")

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

N_BLENDSHAPES = 52


class Landmarks:
    """MediaPipe FaceLandmarker wrapper returning iris, eye refs and head pose."""

    def __init__(self, model_path: str = MODEL_PATH):
        if not os.path.exists(model_path):
            print("Downloading face landmarker model...")
            urllib.request.urlretrieve(MODEL_URL, model_path)
            print("Done.")
        opts = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)
        self.blendshape_names = []   # filled on the first detection (52 MediaPipe names)

    @staticmethod
    def extract_head_pose(transformation_matrix):
        """Return (yaw, pitch, roll) in radians from a 4x4 face transform matrix.

        Uses the XYZ intrinsic (Tait-Bryan) decomposition with gimbal-lock guard.
        Returns (0.0, 0.0, 0.0) if the matrix is None or degenerate.
        """
        if transformation_matrix is None:
            return 0.0, 0.0, 0.0

        rot = np.asarray(transformation_matrix, dtype=np.float64)[:3, :3]

        # Guard against gimbal lock near +/- 90 deg pitch
        sy = np.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
        if sy >= 1e-6:
            pitch = np.arctan2(rot[2, 1], rot[2, 2])
            yaw = np.arctan2(-rot[2, 0], sy)
            roll = np.arctan2(rot[1, 0], rot[0, 0])
        else:
            pitch = np.arctan2(-rot[1, 2], rot[1, 1])
            yaw = np.arctan2(-rot[2, 0], sy)
            roll = 0.0

        return float(yaw), float(pitch), float(roll)

    def detect(self, frame):
        """Extract iris, eye refs and head pose from one BGR frame.

        Returns a dict with keys:
            left_iris, right_iris     : (x, y) pixel tuples (iris centres), sub-pixel floats
            lcL, rcL, lcR, rcR        : eye corner pixel tuples (floats)
            topL, botL, topR, botR    : upper/lower lid pixel tuples (floats)
            yaw, pitch, roll          : head pose in radians (floats)
            raw_landmarks             : (478, 3) float32, MediaPipe normalised x, y, z of every landmark
            blendshapes               : (52,) float32 blendshape scores (NaN if unavailable)
            transform                 : (4, 4) float32 canonical-face -> camera matrix (NaN if unavailable)
            frame_size                : (width, height) of the frame in pixels

        Pixel positions are NOT rounded: the vertical iris movement is well below one pixel, so
        rounding would remove it. Cast to int only for drawing.

        Returns None if no face was detected.
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None

        lm = result.face_landmarks[0]

        def pixel(idx):
            return lm[idx].x * w, lm[idx].y * h

        def iris_centre(idxs):
            return (sum(lm[i].x for i in idxs) / len(idxs) * w,
                    sum(lm[i].y for i in idxs) / len(idxs) * h)

        transform = None
        if result.facial_transformation_matrixes:
            transform = result.facial_transformation_matrixes[0]
        yaw, pitch, roll = self.extract_head_pose(transform)

        blendshapes = np.full(N_BLENDSHAPES, np.nan, dtype=np.float32)
        if result.face_blendshapes:
            categories = result.face_blendshapes[0]
            if not self.blendshape_names:
                self.blendshape_names = [c.category_name for c in categories]
            blendshapes = np.array([c.score for c in categories], dtype=np.float32)

        return {
            "left_iris": iris_centre(LEFT_IRIS),
            "right_iris": iris_centre(RIGHT_IRIS),
            "lcL": pixel(LEFT_CORNER[0]), "rcL": pixel(LEFT_CORNER[1]),
            "lcR": pixel(RIGHT_CORNER[0]), "rcR": pixel(RIGHT_CORNER[1]),
            "topL": pixel(LEFT_TOP), "botL": pixel(LEFT_BOTTOM),
            "topR": pixel(RIGHT_TOP), "botR": pixel(RIGHT_BOTTOM),
            "yaw": yaw, "pitch": pitch, "roll": roll,
            "raw_landmarks": np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32),
            "blendshapes": blendshapes,
            "transform": (np.asarray(transform, dtype=np.float32) if transform is not None
                          else np.full((4, 4), np.nan, dtype=np.float32)),
            "frame_size": (w, h),
        }
