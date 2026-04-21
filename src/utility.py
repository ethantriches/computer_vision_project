import os
import tkinter as tk
import numpy as np


IMAGES_DIR = "data/images"


def save_figure(fig, filename: str) -> str:
    os.makedirs(IMAGES_DIR, exist_ok=True)
    path = os.path.join(IMAGES_DIR, filename)
    fig.savefig(path, bbox_inches="tight")
    print(f"Saved figure: {path}")
    return path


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