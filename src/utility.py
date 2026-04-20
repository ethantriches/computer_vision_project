import tkinter as tk
import numpy as np


def get_screen_resolution():
    """Get the screen resolution of the current device."""
    root = tk.Tk()
    root.withdraw()
    width = root.winfo_screenwidth()
    height = root.winfo_screenheight()
    root.destroy()
    return width, height


def gaze_distance(gaze_x, gaze_y, point_x, point_y):
    """Euclidean distance between gaze point and target point in pixels."""
    return float(np.sqrt((gaze_x - point_x) ** 2 + (gaze_y - point_y) ** 2))


def gaze_is_calibrated(gaze_x, gaze_y, point_x, point_y, threshold):
    """Return True if the gaze is within `threshold` pixels of the target point."""
    return gaze_distance(gaze_x, gaze_y, point_x, point_y) < threshold

def compute_yaw_face_angle(landmarks):
    """Estimate head yaw angle from facial landmarks."""
    left_eye = landmarks[36:42]  # Left eye landmarks
    right_eye = landmarks[42:48]  # Right eye landmarks

    left_eye_center = np.mean(left_eye, axis=0)
    right_eye_center = np.mean(right_eye, axis=0)

    delta_x = right_eye_center[0] - left_eye_center[0]
    delta_y = right_eye_center[1] - left_eye_center[1]

    yaw_angle = np.arctan2(delta_y, delta_x) * (180.0 / np.pi)
    return float(yaw_angle)