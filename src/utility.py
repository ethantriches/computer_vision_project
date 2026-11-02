import os
import random
import tkinter as tk
import numpy as np


IMAGES_DIR = "data/images"


def save_figure(fig, filename: str) -> str:
    os.makedirs(IMAGES_DIR, exist_ok=True)
    path = os.path.join(IMAGES_DIR, filename)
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
