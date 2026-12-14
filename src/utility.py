import os
import random
import tkinter as tk

import cv2
import numpy as np


IMAGES_DIR = "data/images"
CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720   # requested webcam resolution


def open_camera(index: int = 0):
    """Open the webcam and request CAMERA_WIDTH x CAMERA_HEIGHT.

    More pixels on the eye means finer iris/eyelid positions. A camera that does not support the
    size keeps its own default, so always read the real size from the frames.
    """
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    return cap


def save_figure(fig, filename: str) -> str:
    # A bare filename goes to IMAGES_DIR; a filename that includes a directory is used as given.
    path = filename if os.path.dirname(filename) else os.path.join(IMAGES_DIR, filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    print(f"Saved figure: {path}")
    return path


def get_screen_resolution() -> tuple:
    """Get the screen resolution of the current device."""
    root = tk.Tk()
    root.withdraw()
    width = root.winfo_screenwidth()
    height = root.winfo_screenheight()
    root.destroy()
    return width, height

def gaze_distance(gaze_x, gaze_y, point_x, point_y)->float:
    """Euclidean distance between gaze point and target point in pixels."""
    return float(np.sqrt((gaze_x - point_x) ** 2 + (gaze_y - point_y) ** 2))


def gaze_is_calibrated(gaze_x : float, gaze_y : float, 
                       point_x : float, point_y : float, threshold : float) -> bool:
    """Return True if the gaze is within `threshold` pixels of the target point."""
    return gaze_distance(gaze_x, gaze_y, point_x, point_y) < threshold

def random_coordinate(boundary_x: float, boundary_y: float) -> tuple:
    if boundary_x < 0 or boundary_y < 0:
        raise ValueError("Boundaries must be >= 0.")
    return (random.uniform(0, boundary_x), random.uniform(0, boundary_y))


def collision(center : tuple, radius : float, coord_gaze : tuple) -> bool:
    if np.sqrt((center[0] - coord_gaze[0])**2 + (center[1] - coord_gaze[1])**2) <= radius:
        return True
    return False

def standard_scaler(data: np.ndarray) -> np.ndarray:
    """Standardize the data to have mean 0 and std 1."""
    if data.size == 0:
        return data
    mean = np.mean(data)
    std = np.std(data)
    if data.ndim > 1:
        std[std == 0] = 1.0
    return (data - mean) / std
