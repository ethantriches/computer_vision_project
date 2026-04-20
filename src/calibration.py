"""9-point gaze calibration using 4D gaze features and affine+quadratic regression.

Run from the project root:  python -m src.calibration

Keys:
    s - start calibration (collects all 9 points automatically)
    q - quit
"""

import os
import time
import cv2
import numpy as np
from scipy.stats import trim_mean

from src import utility
from src.landmarks import make_landmarker, get_iris_positions
from src.gaze import extract_gaze_features
from src.regression import fit_polynomial, apply_polynomial, save_coefficients
from src.OneEuroFilter import OneEuroFilter


SCREEN_WIDTH, SCREEN_HEIGHT = utility.get_screen_resolution()

FRAME_TO_SKIP = 10
FRAME_TO_COLLECT = 90

_FREQ = 30.0
_MIN_CUTOFF = 1.0
_BETA = 0.007

LIST_OF_POINTS = [
    [0.1, 0.1], [0.5, 0.1], [0.9, 0.1],
    [0.1, 0.5], [0.5, 0.5], [0.9, 0.5],
    [0.1, 0.9], [0.5, 0.9], [0.9, 0.9],
]


def to_pixel_coordinates(norm_x, norm_y):
    return int(norm_x * SCREEN_WIDTH), int(norm_y * SCREEN_HEIGHT)


def main():
    os.makedirs("data/calibration", exist_ok=True)

    landmarker = make_landmarker()
    cap = cv2.VideoCapture(0)

    screen_targets_px = np.array(
        [to_pixel_coordinates(x, y) for x, y in LIST_OF_POINTS],
        dtype=np.float32,
    )

    feature_sums = np.zeros((len(LIST_OF_POINTS), 4), dtype=np.float64)
    feature_samples = [[] for _ in range(len(LIST_OF_POINTS))]

    filt_left_x  = OneEuroFilter(freq=_FREQ, mincutoff=_MIN_CUTOFF, beta=_BETA)
    filt_left_y  = OneEuroFilter(freq=_FREQ, mincutoff=_MIN_CUTOFF, beta=_BETA)
    filt_right_x = OneEuroFilter(freq=_FREQ, mincutoff=_MIN_CUTOFF, beta=_BETA)
    filt_right_y = OneEuroFilter(freq=_FREQ, mincutoff=_MIN_CUTOFF, beta=_BETA)

    calibrating = False
    collecting = False
    current_point = 0
    collect_frame_count = 0

    cv2.namedWindow('Calibration', cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty('Calibration', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        # Flip horizontally so iris movement matches screen movement
        frame = cv2.flip(frame, 1)

        canvas = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)

        (left, right,
         lcL, rcL, lcR, rcR,
         topL, botL, topR, botR) = get_iris_positions(frame, landmarker)

        features = None
        if left is not None and right is not None:
            t = time.time()
            left  = (filt_left_x (left[0],  t), filt_left_y (left[1],  t))
            right = (filt_right_x(right[0], t), filt_right_y(right[1], t))
            features = extract_gaze_features(
                left, right, lcL, rcL, lcR, rcR, topL, botL, topR, botR
            )

        if calibrating and current_point < len(LIST_OF_POINTS):
            target = to_pixel_coordinates(*LIST_OF_POINTS[current_point])
            cv2.circle(canvas, target, 15, (255, 0, 0), -1)
            cv2.circle(canvas, target, 4, (255, 255, 255), -1)

            cv2.putText(
                canvas,
                f"Point {current_point + 1}/{len(LIST_OF_POINTS)}",
                (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2,
            )
            # Progress indicator for the collection phase
            if collecting:
                total = FRAME_TO_SKIP + FRAME_TO_COLLECT
                phase = ("SETTLE" if collect_frame_count < FRAME_TO_SKIP
                         else "COLLECT")
                cv2.putText(
                    canvas, f"{phase} {collect_frame_count}/{total}",
                    (40, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2,
                )

            if collecting and features is not None:
                if collect_frame_count < FRAME_TO_SKIP:
                    collect_frame_count += 1
                elif collect_frame_count < FRAME_TO_SKIP + FRAME_TO_COLLECT:
                    feature_samples[current_point].append(features)
                    collect_frame_count += 1
                else:
                    samples = np.array(feature_samples[current_point])
                    feature_sums[current_point] = trim_mean(samples, 0.1, axis=0)
                    current_point += 1
                    collect_frame_count = 0

            if current_point == len(LIST_OF_POINTS):
                calibrating = False
                collecting = False
                print("Calibration samples collected. Fitting...")

                coeffs_x = fit_polynomial(feature_sums, screen_targets_px)

                residuals = []
                for g, t in zip(feature_sums, screen_targets_px):
                    px = apply_polynomial(g, coeffs_x)
                    residuals.append(abs(px - t[0]))
                residuals = np.array(residuals)
                print(f"Per-point horizontal residuals (px): {np.round(residuals, 1)}")
                print(f"Mean residual: {residuals.mean():.1f} px | "
                      f"Max: {residuals.max():.1f} px")

                save_coefficients("data/calibration/poly_coeffs.npz", coeffs_x)
                np.save("data/calibration/calibration_features.npy", feature_sums)
                print("Saved to data/calibration/poly_coeffs.npz")

        cv2.imshow('Calibration', canvas)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s') and not calibrating:
            calibrating = True
            collecting = True
            current_point = 0
            collect_frame_count = 0
            feature_sums = np.zeros((len(LIST_OF_POINTS), 4), dtype=np.float64)
            feature_samples = [[] for _ in range(len(LIST_OF_POINTS))]
            print("Calibration started. Follow the blue dot with your eyes.")
            print("Keep your head as still as possible.")

        if key == ord('q'):
            break

        if cv2.getWindowProperty('Calibration', cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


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


if __name__ == "__main__":
    main()