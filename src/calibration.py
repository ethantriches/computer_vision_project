"""Gaze calibration using 7D features (iris offsets + head pose).

Run from the project root:  python -m src.calibration

Calibration points are presented in a RANDOMISED order on every run.
This is critical for breaking the scan-order artifact: when points are shown
in fixed row-by-row order, the natural drift of the user's head as they scan
the grid creates spurious correlations between yaw/roll and screen_y.
Randomising ensures that no feature systematically co-varies with screen
position due to time-in-session drift.

The raw 7D feature stream is filtered by a per-component One Euro Filter
BEFORE the per-point averaging, so landmark jitter is attenuated early and
the trim_mean only has to deal with residual noise.

Keys:
    s - start calibration (collects all points automatically)
    q - quit
"""

import os
import time
import random
import cv2
import numpy as np
from scipy.stats import trim_mean

from src import utility
from src.landmarks import make_landmarker, get_face_data
from src.gaze import extract_gaze_features_from_dict, FEATURE_DIM
from src.regression import (fit_polynomial, apply_polynomial,
                             save_coefficients, print_feature_diagnostics)
from src.filters import MultiOneEuroFilter


SCREEN_WIDTH, SCREEN_HEIGHT = utility.get_screen_resolution()

FRAME_TO_SKIP    = 25   # longer settle: OEF needs ~20 frames to converge after
                        # jumping to a new point, especially for large jumps
FRAME_TO_COLLECT = 70   # slightly more samples -> trim_mean is more stable

# 5x5 grid — order is shuffled at runtime.
LIST_OF_POINTS = [
    [0.10, 0.10], [0.30, 0.10], [0.50, 0.10], [0.70, 0.10], [0.90, 0.10],
    [0.10, 0.30], [0.30, 0.30], [0.50, 0.30], [0.70, 0.30], [0.90, 0.30],
    [0.10, 0.50], [0.30, 0.50], [0.50, 0.50], [0.70, 0.50], [0.90, 0.50],
    [0.10, 0.70], [0.30, 0.70], [0.50, 0.70], [0.70, 0.70], [0.90, 0.70],
    [0.10, 0.90], [0.30, 0.90], [0.50, 0.90], [0.70, 0.90], [0.90, 0.90],
]

RIDGE = 1e-3   # Tikhonov penalty — slightly stronger than before since
               # the Y model is now smaller (less capacity to absorb error)


def to_pixel_coordinates(norm_x, norm_y):
    return int(norm_x * SCREEN_WIDTH), int(norm_y * SCREEN_HEIGHT)


def main():
    os.makedirs("data/calibration", exist_ok=True)

    landmarker = make_landmarker()
    cap = cv2.VideoCapture(0)

    # Pre-build all pixel targets so we can index by shuffled order
    all_targets_px = [to_pixel_coordinates(x, y) for x, y in LIST_OF_POINTS]
    N = len(LIST_OF_POINTS)

    # Storage indexed by LIST_OF_POINTS order (not display order)
    feature_means   = np.zeros((N, FEATURE_DIM), dtype=np.float64)
    feature_samples = [[] for _ in range(N)]
    screen_targets_px = np.array(all_targets_px, dtype=np.float32)

    # Input-side One Euro Filter over the 7D feature stream
    feature_filter = MultiOneEuroFilter(
        n=FEATURE_DIM, freq=30.0, mincutoff=1.0, beta=0.007,
    )

    calibrating       = False
    collecting        = False
    display_idx       = 0       # index into shuffled_order
    shuffled_order    = []      # list of LIST_OF_POINTS indices in display order
    collect_frame_count = 0

    cv2.namedWindow('Calibration', cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty('Calibration', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        canvas = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)

        face = get_face_data(frame, landmarker)
        raw_features = extract_gaze_features_from_dict(face)

        filtered_features = None
        if raw_features is not None:
            filtered_features = feature_filter(
                raw_features, timestamp=time.perf_counter(),
            )

        if calibrating and display_idx < N:
            point_idx = shuffled_order[display_idx]   # index into LIST_OF_POINTS
            target    = all_targets_px[point_idx]

            # Draw the stimulus dot
            cv2.circle(canvas, target, 15, (255, 0, 0), -1)
            cv2.circle(canvas, target, 4,  (255, 255, 255), -1)

            total = FRAME_TO_SKIP + FRAME_TO_COLLECT
            phase = "SETTLE" if collect_frame_count < FRAME_TO_SKIP else "COLLECT"
            cv2.putText(
                canvas,
                f"Point {display_idx + 1}/{N}  {phase} {collect_frame_count}/{total}",
                (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2,
            )

            # Draw a small progress bar at the bottom so the user can glance
            # at the dot without needing to read the text
            bar_w = int(SCREEN_WIDTH * collect_frame_count / total)
            bar_col = (0, 180, 255) if phase == "SETTLE" else (0, 255, 100)
            cv2.rectangle(canvas,
                          (0, SCREEN_HEIGHT - 8),
                          (bar_w, SCREEN_HEIGHT), bar_col, -1)

            if collecting and filtered_features is not None:
                if collect_frame_count < FRAME_TO_SKIP:
                    collect_frame_count += 1
                elif collect_frame_count < total:
                    feature_samples[point_idx].append(filtered_features.copy())
                    collect_frame_count += 1
                else:
                    samples = np.array(feature_samples[point_idx])
                    feature_means[point_idx] = trim_mean(samples, 0.1, axis=0)
                    display_idx += 1
                    collect_frame_count = 0
                    feature_filter.reset()   # prevent cross-point OEF lag

            if display_idx == N:
                calibrating = False
                collecting  = False
                print("\nCalibration samples collected. Fitting...")
                print_feature_diagnostics(feature_means, screen_targets_px)

                model = fit_polynomial(
                    feature_means, screen_targets_px, ridge=RIDGE,
                )

                residuals_x, residuals_y, residuals_2d = [], [], []
                for g, t in zip(feature_means, screen_targets_px):
                    px_pred, py_pred = apply_polynomial(g, model)
                    residuals_x.append(abs(px_pred - t[0]))
                    residuals_y.append(abs(py_pred - t[1]))
                    residuals_2d.append(float(np.hypot(px_pred - t[0],
                                                        py_pred - t[1])))
                residuals_x  = np.array(residuals_x)
                residuals_y  = np.array(residuals_y)
                residuals_2d = np.array(residuals_2d)
                print(f"Per-point X residuals (px): {np.round(residuals_x, 1)}")
                print(f"Per-point Y residuals (px): {np.round(residuals_y, 1)}")
                print(f"Mean X residual : {residuals_x.mean():.1f} px | "
                      f"Max: {residuals_x.max():.1f} px")
                print(f"Mean Y residual : {residuals_y.mean():.1f} px | "
                      f"Max: {residuals_y.max():.1f} px")
                print(f"Mean 2D residual: {residuals_2d.mean():.1f} px | "
                      f"Max: {residuals_2d.max():.1f} px")
                print(f"X gain: slope={model['gain_x'][0]:.3f}  "
                      f"intercept={model['gain_x'][1]:.1f}")
                print(f"Y gain: slope={model['gain_y'][0]:.3f}  "
                      f"intercept={model['gain_y'][1]:.1f}")

                save_coefficients("data/calibration/poly_coeffs.npz", model)
                np.save("data/calibration/calibration_features.npy",
                        feature_means)
                print("Saved to data/calibration/poly_coeffs.npz")

        cv2.imshow('Calibration', canvas)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s') and not calibrating:
            calibrating   = True
            collecting    = True
            display_idx   = 0
            collect_frame_count = 0
            # Shuffle point order — critical for removing scan-order artifacts
            shuffled_order = list(range(N))
            random.shuffle(shuffled_order)
            feature_means   = np.zeros((N, FEATURE_DIM), dtype=np.float64)
            feature_samples = [[] for _ in range(N)]
            feature_filter.reset()
            print("Calibration started (randomised order).")
            print("Follow the blue dot. Small natural head movements are fine.")
            print(f"Display order: {[p+1 for p in shuffled_order]}")

        if key == ord('q'):
            break

        if cv2.getWindowProperty('Calibration', cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()