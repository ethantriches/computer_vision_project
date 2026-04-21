"""Gaze calibration using 7D features (iris offsets + head pose).

Run from the project root:  python -m src.calibration

The feature vector is (lx, ly, rx, ry, yaw, pitch, roll). We fit a single
affine model per screen axis, so 8 parameters per axis.

The raw 7D feature stream is filtered by a per-component One Euro Filter
BEFORE the per-point averaging, so landmark jitter is attenuated early and
the trim_mean only has to deal with residual noise.

Keys:
    s - start calibration (collects all points automatically)
    q - quit
"""

import os
import time
import cv2
import numpy as np
from scipy.stats import trim_mean

from src import utility
from src.landmarks import make_landmarker, get_face_data
from src.gaze import extract_gaze_features_from_dict, FEATURE_DIM
from src.regression import fit_polynomial, apply_polynomial, save_coefficients
from src.filters import MultiOneEuroFilter


SCREEN_WIDTH, SCREEN_HEIGHT = utility.get_screen_resolution()

FRAME_TO_SKIP = 15         # slightly longer settle so OEF converges
FRAME_TO_COLLECT = 60

# Default grid. 5x5 (25 pts) gives 17 DOF per axis -> much more robust than 9.
# Swap back to a 3x3 grid if you prefer a faster calibration.
LIST_OF_POINTS = [
    [0.10, 0.10], [0.30, 0.10], [0.50, 0.10], [0.70, 0.10], [0.90, 0.10],
    [0.10, 0.30], [0.30, 0.30], [0.50, 0.30], [0.70, 0.30], [0.90, 0.30],
    [0.10, 0.50], [0.30, 0.50], [0.50, 0.50], [0.70, 0.50], [0.90, 0.50],
    [0.10, 0.70], [0.30, 0.70], [0.50, 0.70], [0.70, 0.70], [0.90, 0.70],
    [0.10, 0.90], [0.30, 0.90], [0.50, 0.90], [0.70, 0.90], [0.90, 0.90],
]

# Small Tikhonov penalty: keeps the solve well-conditioned when head pose
# barely varies (near-constant columns). Set to 0.0 for plain lstsq.
RIDGE = 1e-4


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

    feature_means = np.zeros((len(LIST_OF_POINTS), FEATURE_DIM), dtype=np.float64)
    feature_samples = [[] for _ in range(len(LIST_OF_POINTS))]

    # Input-side One Euro Filter over the 7D feature stream
    feature_filter = MultiOneEuroFilter(
        n=FEATURE_DIM, freq=30.0, mincutoff=1.0, beta=0.007,
    )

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

        # Must match the flip used at inference time
        frame = cv2.flip(frame, 1)

        canvas = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)

        face = get_face_data(frame, landmarker)
        raw_features = extract_gaze_features_from_dict(face)

        # Filter every frame we get a feature, whether collecting or not —
        # keeps the filter's internal state coherent across the session.
        filtered_features = None
        if raw_features is not None:
            filtered_features = feature_filter(raw_features, timestamp=time.perf_counter())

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
            if collecting:
                total = FRAME_TO_SKIP + FRAME_TO_COLLECT
                phase = "SETTLE" if collect_frame_count < FRAME_TO_SKIP else "COLLECT"
                cv2.putText(
                    canvas, f"{phase} {collect_frame_count}/{total}",
                    (40, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2,
                )

            if collecting and filtered_features is not None:
                if collect_frame_count < FRAME_TO_SKIP:
                    collect_frame_count += 1
                elif collect_frame_count < FRAME_TO_SKIP + FRAME_TO_COLLECT:
                    feature_samples[current_point].append(filtered_features.copy())
                    collect_frame_count += 1
                else:
                    samples = np.array(feature_samples[current_point])
                    feature_means[current_point] = trim_mean(samples, 0.1, axis=0)
                    current_point += 1
                    collect_frame_count = 0
                    # Reset OEF state between points to prevent cross-point lag
                    feature_filter.reset()

            if current_point == len(LIST_OF_POINTS):
                calibrating = False
                collecting = False
                print("Calibration samples collected. Fitting...")

                coeffs_x, coeffs_y = fit_polynomial(
                    feature_means, screen_targets_px, ridge=RIDGE,
                )

                residuals_x, residuals_y, residuals_2d = [], [], []
                for g, t in zip(feature_means, screen_targets_px):
                    px, py = apply_polynomial(g, coeffs_x, coeffs_y)
                    residuals_x.append(abs(px - t[0]))
                    residuals_y.append(abs(py - t[1]))
                    residuals_2d.append(float(np.hypot(px - t[0], py - t[1])))
                residuals_x = np.array(residuals_x)
                residuals_y = np.array(residuals_y)
                residuals_2d = np.array(residuals_2d)
                print(f"Per-point X residuals (px): {np.round(residuals_x, 1)}")
                print(f"Per-point Y residuals (px): {np.round(residuals_y, 1)}")
                print(f"Mean X residual: {residuals_x.mean():.1f} px | "
                      f"Max: {residuals_x.max():.1f} px")
                print(f"Mean Y residual: {residuals_y.mean():.1f} px | "
                      f"Max: {residuals_y.max():.1f} px")
                print(f"Mean 2D residual: {residuals_2d.mean():.1f} px | "
                      f"Max: {residuals_2d.max():.1f} px")

                save_coefficients(
                    "data/calibration/poly_coeffs.npz", coeffs_x, coeffs_y,
                )
                np.save("data/calibration/calibration_features.npy", feature_means)
                print("Saved to data/calibration/poly_coeffs.npz")

        cv2.imshow('Calibration', canvas)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s') and not calibrating:
            calibrating = True
            collecting = True
            current_point = 0
            collect_frame_count = 0
            feature_means = np.zeros(
                (len(LIST_OF_POINTS), FEATURE_DIM), dtype=np.float64,
            )
            feature_samples = [[] for _ in range(len(LIST_OF_POINTS))]
            feature_filter.reset()
            print("Calibration started. Follow the blue dot with your eyes.")
            print("Keep your head roughly still; small natural motion is fine.")

        if key == ord('q'):
            break

        if cv2.getWindowProperty('Calibration', cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()