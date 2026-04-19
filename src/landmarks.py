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
        output_facial_transformation_matrixes=False,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(opts)


def get_iris_positions(frame, landmarker):
    """Return iris centers and eye reference points for both eyes.

    Returns a 10-tuple of Nones if no face is detected.
    """
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        return (None,) * 10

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

    return (left_centre, right_centre,
            left_corner_L, right_corner_L, left_corner_R, right_corner_R,
            top_L, bot_L, top_R, bot_R)