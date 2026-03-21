import numpy as np


def normalise_iris(iris_center, eye_left_corner, eye_right_corner, eye_top, eye_bottom) -> tuple:
    eye_width  = eye_right_corner[0] - eye_left_corner[0]
    eye_height = eye_bottom[1] - eye_top[1]

    eye_width  = abs(eye_width)
    eye_height = abs(eye_height)

    if eye_height == 0 or eye_width == 0:
        raise ValueError("Eye corners are too close together")

    norm_x = (iris_center[0] - eye_left_corner[0]) / eye_width * 2 - 1
    norm_y = (iris_center[1] - eye_top[1])          / eye_height * 2 - 1
    return (norm_x, norm_y)

def calculate_pitch(norm_y: float) -> float:
    return np.arcsin(np.clip(norm_y, -1.0, 1.0))

def calculate_yaw(norm_x: float) -> float:
    return np.arccos(np.clip(norm_x, -1.0, 1.0))
