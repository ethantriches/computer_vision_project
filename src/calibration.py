import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os
import numpy as np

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
# Person's LEFT eye (appears on RIGHT side of image)
LEFT_IRIS    = [474, 475, 476, 477]
LEFT_CORNER  = (263, 362)
LEFT_TOP     = 386   # left eye upper lid
LEFT_BOTTOM  = 374   # left eye lower lid

# Person's RIGHT eye (appears on LEFT side of image)
RIGHT_IRIS   = [469, 470, 471, 472]
RIGHT_CORNER = (33, 133)
RIGHT_TOP    = 159   # right eye upper lid
RIGHT_BOTTOM = 145   # right eye lower lid

# Screen dimensions (for normalization reference)
SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1080

# Calibration parameters
FRAME_TO_SKIP = 10 # Number of frames to skip before taking a calibration sample
FRAME_TO_COLLECT = 50 # Number of frames to collect for calibration

LIST_OF_POINTS = [[0.1, 0.1], [0.5, 0.1], [0.9, 0.1], [0.1, 0.5], [0.5, 0.5], [0.9, 0.5], [0.1, 0.9], [0.5, 0.9], [0.9, 0.9]]

POINTS_FOR_CALIBRATION = np.array(LIST_OF_POINTS, dtype = np.float32)

def to_pixel_coordinates(norm_x, norm_y):
    pixel_x = int(norm_x * SCREEN_WIDTH)
    pixel_y = int(norm_y * SCREEN_HEIGHT)
    return pixel_x, pixel_y

if __name__ == "__main__":
    from landmarks import make_landmarker, get_iris_positions
    from gaze import normalise_iris, calculate_pitch, calculate_yaw

    landmarker = make_landmarker()
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        left, right, lcL, rcL, lcR, rcR, topL, botL, topR, botR = get_iris_positions(frame, landmarker)

        if left and right:
            cv2.circle(frame, left,  5, (0, 255, 0),   -1)  # left iris center - green
            cv2.circle(frame, right, 5, (0, 255, 0),   -1)  # right iris center - green

            center_L = left
            center_R = right

            norm_L = normalise_iris(left,  lcL, rcL, topL, botL)
            norm_R = normalise_iris(right, lcR, rcR, topR, botR)
            
            if norm_L == None or norm_R == None:
                continue

            print(f"norm_l:{norm_L}  norm_r:{norm_R}")

            pitch_L = calculate_pitch(norm_L[1])
            pitch_R = calculate_pitch(norm_R[1])
            yaw_L   = calculate_yaw(norm_L[0])
            yaw_R   = calculate_yaw(norm_R[0])
            

            length = 50

            # End points in pixel space, starting from iris center
            end_L = (int(center_L[0] + length * np.sin(yaw_L)),
                    int(center_L[1] - length * np.sin(pitch_L)))

            end_R = (int(center_R[0] + length * np.sin(yaw_R)),
                    int(center_R[1] - length * np.sin(pitch_R)))

            cv2.arrowedLine(frame, (int(center_L[0]), int(center_L[1])), end_L, (0, 0, 255), 2)
            cv2.arrowedLine(frame, (int(center_R[0]), int(center_R[1])), end_R, (0, 0, 255), 2)

        cv2.imshow('Gaze', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        if cv2.getWindowProperty('Gaze', cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
