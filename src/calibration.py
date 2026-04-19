import cv2
import numpy as np
import os

from . import utility
from .landmarks import get_iris_positions
from .gaze import normalise_iris, calculate_pitch, calculate_yaw

# Iris landmark indices
LEFT_IRIS    = [474, 475, 476, 477]
LEFT_CORNER  = (263, 362)
LEFT_TOP     = 386
LEFT_BOTTOM  = 374

RIGHT_IRIS   = [469, 470, 471, 472]
RIGHT_CORNER = (33, 133)
RIGHT_TOP    = 159
RIGHT_BOTTOM = 145

SCREEN_WIDTH, SCREEN_HEIGHT = utility.get_screen_resolution()

FRAME_TO_SKIP    = 10
FRAME_TO_COLLECT = 50

LIST_OF_POINTS = [
    [0.1, 0.1], [0.5, 0.1], [0.9, 0.1],
    [0.1, 0.5], [0.5, 0.5], [0.9, 0.5],
    [0.1, 0.9], [0.5, 0.9], [0.9, 0.9],
]
POINTS_FOR_CALIBRATION = np.array(LIST_OF_POINTS, dtype=np.float32)


def _to_pixel(norm_x, norm_y):
    return int(norm_x * SCREEN_WIDTH), int(norm_y * SCREEN_HEIGHT)


def _gaze_from_frame(frame, landmarker):
    """Return (gaze_x, gaze_y) in radians, or None if detection failed."""
    left, right, lcL, rcL, lcR, rcR, topL, botL, topR, botR = get_iris_positions(frame, landmarker)
    if not (left and right):
        return None
    norm_L = normalise_iris(left,  lcL, rcL, topL, botL)
    norm_R = normalise_iris(right, lcR, rcR, topR, botR)
    if norm_L is None or norm_R is None:
        return None
    gaze_x = (calculate_yaw(norm_L[0])   + calculate_yaw(norm_R[0]))   / 2
    gaze_y = (calculate_pitch(norm_L[1]) + calculate_pitch(norm_R[1])) / 2
    return gaze_x, gaze_y


def run_calibration(landmarker, cap):
    """
    9-point calibration loop.
    Press 's' to start, 'q' to quit.
    Returns the computed homography matrix H, or None if not completed.
    """
    calibration_matrix = np.zeros((len(LIST_OF_POINTS), 2), dtype=np.float32)
    calibrating        = False
    current_point      = 0
    collecting         = False
    collect_frame_count = 0
    H = None

    print("Calibration: press 's' to start, 'q' to quit.")

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        canvas = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)
        gaze = _gaze_from_frame(frame, landmarker)

        if gaze and calibrating and current_point < len(LIST_OF_POINTS):
            gaze_x, gaze_y = gaze
            target = _to_pixel(*LIST_OF_POINTS[current_point])
            cv2.circle(canvas, target, 10, (255, 0, 0), -1)

            if collecting:
                if collect_frame_count < FRAME_TO_SKIP:
                    collect_frame_count += 1
                elif collect_frame_count < FRAME_TO_SKIP + FRAME_TO_COLLECT:
                    calibration_matrix[current_point] += np.array([gaze_x, gaze_y])
                    collect_frame_count += 1
                elif collect_frame_count == FRAME_TO_SKIP + FRAME_TO_COLLECT:
                    calibration_matrix[current_point] /= FRAME_TO_COLLECT
                    current_point += 1
                    collect_frame_count = 0

            if current_point == len(LIST_OF_POINTS):
                calibrating = False
                collecting  = False
                os.makedirs("data/calibration", exist_ok=True)
                np.save("data/calibration/calibration_matrix.npy", calibration_matrix)
                H, _ = cv2.findHomography(calibration_matrix, POINTS_FOR_CALIBRATION)
                np.save("data/calibration/homography.npy", H)
                print("Calibration complete! Homography saved to data/calibration/homography.npy")

        cv2.imshow('Calibration', canvas)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            calibrating         = True
            current_point       = 0
            collecting          = True
            collect_frame_count = 0
            calibration_matrix  = np.zeros((len(LIST_OF_POINTS), 2), dtype=np.float32)
            print("Calibration started.")

        if key == ord('c') and calibrating and not collecting:
            collecting          = True
            collect_frame_count = 0

        if key == ord('q'):
            break

        if cv2.getWindowProperty('Calibration', cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()
    return H


def test_homography(landmarker, cap):
    """
    Live homography test: draws a green dot on screen at the predicted gaze position.
    Requires data/calibration/homography.npy to exist (run calibration first).
    Press 'q' to quit.
    """
    homography_path = "data/calibration/homography.npy"
    if not os.path.exists(homography_path):
        print("No homography found. Run calibration first (--mode calibrate).")
        return

    H = np.load(homography_path)
    print("Homography test: look around and verify the dot follows your gaze. Press 'q' to quit.")

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        canvas = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)
        gaze = _gaze_from_frame(frame, landmarker)

        if gaze:
            gaze_x, gaze_y = gaze
            gaze_pt   = np.array([[[gaze_x, gaze_y]]], dtype=np.float32)
            screen_pt = cv2.perspectiveTransform(gaze_pt, H)[0][0]

            px = int(np.clip(screen_pt[0], 0.0, 1.0) * SCREEN_WIDTH)
            py = int(np.clip(screen_pt[1], 0.0, 1.0) * SCREEN_HEIGHT)
            cv2.circle(canvas, (px, py), 20, (0, 255, 0), -1)

        cv2.imshow('Homography Test', canvas)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        if cv2.getWindowProperty('Homography Test', cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()
