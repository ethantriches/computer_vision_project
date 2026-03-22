import numpy as np


def normalise_iris(iris_center, eye_left_corner, eye_right_corner, eye_top, eye_bottom) -> tuple:
    eye_width  = eye_right_corner[0] - eye_left_corner[0]
    eye_height = eye_bottom[1] - eye_top[1]

    eye_width  = abs(eye_width)
    eye_height = abs(eye_height)

    if eye_height < eye_width * 0.15:  # typical open eye is ~0.25-0.4 ratio
        return None  # signal "eye closed"
    
    # we take the minimum to ensure that we have a reference point that does not change
    #based on the position of the face
    ref_x  = min(eye_left_corner[0], eye_right_corner[0])
    ref_y  = min(eye_top[1], eye_bottom[1])
    norm_x = (iris_center[0] - ref_x) / (eye_width  / 2) - 1
    norm_y = (iris_center[1] - ref_y) / (eye_height / 2) - 1
    return (norm_x, norm_y)

def calculate_pitch(norm_y: float) -> float:
    return np.arcsin(np.clip(-norm_y, -1.0, 1.0))

def calculate_yaw(norm_x: float) -> float:
    return np.arcsin(np.clip(norm_x, -1.0, 1.0))
