import cv2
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
        MODEL_PATH
    )
    print("Done.")

# Iris indices
LEFT_IRIS  = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

def make_landmarker():
    base_opts = python.BaseOptions(model_asset_path=MODEL_PATH)
    opts = vision.FaceLandmarkerOptions(
        base_options=base_opts,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1
    )
    return vision.FaceLandmarker.create_from_options(opts)

def get_iris_positions(frame, landmarker):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        return None, None

    lm = result.face_landmarks[0]

    left_iris = [(lm[i].x, lm[i].y) for i in LEFT_IRIS]
    right_iris = [(lm[i].x, lm[i].y) for i in RIGHT_IRIS]

    left_centre  = (
        int(sum(p[0] for p in left_iris)  / 4 * w),
        int(sum(p[1] for p in left_iris)  / 4 * h)
    )
    right_centre = (
        int(sum(p[0] for p in right_iris) / 4 * w),
        int(sum(p[1] for p in right_iris) / 4 * h)
    )

    return left_centre, right_centre