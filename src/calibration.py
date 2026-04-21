"""9-point gaze calibration (single session, ridge regression model).

Run from the project root:  python -m src.calibration

Keys:
    s - start calibration (collects all 9 points automatically)
    q - quit

IMPORTANT - calibration protocol:
---------------------------------
Tell the user to follow the dot with their eyes but to let their head
move NATURALLY as it would during normal use — DON'T try to hold the
head rigid. A few degrees of natural head-pose variation per point is
what lets the model's interaction terms learn how head motion and gaze
direction combine. If the user holds their head perfectly still, yaw
will barely vary during calibration and the regression cannot learn
the interaction coefficients.
"""

import os
import time
import cv2
import numpy as np
from scipy.stats import trim_mean

from src import utility
from src.landmarks import make_landmarker, get_iris_positions
from src.gaze import extract_gaze_features
from src.regression import fit_ridge, apply_ridge, save_model, N_FEATURES
from src.OneEuroFilter import OneEuroFilter


SCREEN_WIDTH, SCREEN_HEIGHT = utility.get_screen_resolution()

FRAME_TO_SKIP = 10
FRAME_TO_COLLECT = 120   # longer collection window -> captures more head-pose variation

# OneEuro filter parameters (must match main.py)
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

    # Per-point trimmed-mean of the 7D feature vectors.
    feature_sums = np.zeros((len(LIST_OF_POINTS), N_FEATURES), dtype=np.float64)
    feature_samples = [[] for _ in range(len(LIST_OF_POINTS))]

    # Iris-coordinate filters (same as main.py).
    filt_left_x  = OneEuroFilter(freq=_FREQ, mincutoff=_MIN_CUTOFF, beta=_BETA)
    filt_left_y  = OneEuroFilter(freq=_FREQ, mincutoff=_MIN_CUTOFF, beta=_BETA)
    filt_right_x = OneEuroFilter(freq=_FREQ, mincutoff=_MIN_CUTOFF, beta=_BETA)
    filt_right_y = OneEuroFilter(freq=_FREQ, mincutoff=_MIN_CUTOFF, beta=_BETA)
    # Head-pose filters (must match main.py to avoid train/test mismatch).
    filt_yaw   = OneEuroFilter(freq=_FREQ, mincutoff=_MIN_CUTOFF, beta=_BETA)
    filt_pitch = OneEuroFilter(freq=_FREQ, mincutoff=_MIN_CUTOFF, beta=_BETA)
    filt_roll  = OneEuroFilter(freq=_FREQ, mincutoff=_MIN_CUTOFF, beta=_BETA)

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
         topL, botL, topR, botR,
         yaw, pitch, roll) = get_iris_positions(frame, landmarker)

        features = None
        if left is not None and right is not None and yaw is not None:
            t = time.time()
            left  = (filt_left_x (left[0],  t), filt_left_y (left[1],  t))
            right = (filt_right_x(right[0], t), filt_right_y(right[1], t))
            gaze_feats = extract_gaze_features(
                left, right, lcL, rcL, lcR, rcR, topL, botL, topR, botR
            )
            if gaze_feats is not None:
                f_yaw   = filt_yaw  (yaw,   t)
                f_pitch = filt_pitch(pitch, t)
                f_roll  = filt_roll (roll,  t)
                # Assemble 7D feature: (lx, ly, rx, ry, yaw, pitch, roll)
                features = np.append(gaze_feats, [f_yaw, f_pitch, f_roll])

        # Head pose overlay — always visible when a face is detected.
        if yaw is not None:
            box_x, box_y = SCREEN_WIDTH - 280, 20
            cv2.rectangle(canvas, (box_x - 10, box_y - 5),
                          (box_x + 270, box_y + 80), (40, 40, 40), -1)
            cv2.putText(canvas, f"Yaw:   {np.degrees(yaw):+6.1f} deg",
                        (box_x, box_y + 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (180, 220, 255), 1)
            cv2.putText(canvas, f"Pitch: {np.degrees(pitch):+6.1f} deg",
                        (box_x, box_y + 48), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (180, 220, 255), 1)
            cv2.putText(canvas, f"Roll:  {np.degrees(roll):+6.1f} deg",
                        (box_x, box_y + 74), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (180, 220, 255), 1)

        if calibrating and current_point < len(LIST_OF_POINTS):
            target = to_pixel_coordinates(*LIST_OF_POINTS[current_point])
            cv2.circle(canvas, target, 15, (255, 0, 0), -1)
            cv2.circle(canvas, target, 4, (255, 255, 255), -1)

            cv2.putText(
                canvas,
                f"Point {current_point + 1}/{len(LIST_OF_POINTS)}  "
                f"(let your head move naturally)",
                (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2,
            )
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
                    # Diagnostic: how much did yaw vary during this point?
                    yaw_std_deg = np.degrees(samples[:, 4].std())
                    print(f"Point {current_point + 1}: "
                          f"yaw std over collection = {yaw_std_deg:.2f} deg")
                    current_point += 1
                    collect_frame_count = 0

            if current_point == len(LIST_OF_POINTS):
                calibrating = False
                collecting = False
                print("\nCalibration samples collected. Fitting ridge model...")

                model = fit_ridge(feature_sums, screen_targets_px)

                residuals = []
                for g, t in zip(feature_sums, screen_targets_px):
                    px = apply_ridge(g, model)
                    residuals.append(abs(px - t[0]))
                residuals = np.array(residuals)
                print(f"Per-point horizontal residuals (px): {np.round(residuals, 1)}")
                print(f"Mean residual: {residuals.mean():.1f} px | "
                      f"Max: {residuals.max():.1f} px")

                # Report standardized coefficients for diagnostic purposes.
                labels = ['intercept', 'lx', 'rx', 'yaw', 'pitch', 'roll',
                          'lx*yaw', 'rx*yaw']
                print("\nStandardized coefficients (higher |value| -> "
                      "feature contributes more):")
                for lab, c in zip(labels, model['coeffs_x']):
                    print(f"  {lab:10s} = {c:+8.1f}")

                save_model("data/calibration/poly_coeffs.npz", model)
                np.save("data/calibration/calibration_features.npy", feature_sums)
                print("\nSaved to data/calibration/poly_coeffs.npz")

        cv2.imshow('Calibration', canvas)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s') and not calibrating:
            calibrating = True
            collecting = True
            current_point = 0
            collect_frame_count = 0
            feature_sums = np.zeros((len(LIST_OF_POINTS), N_FEATURES),
                                    dtype=np.float64)
            feature_samples = [[] for _ in range(len(LIST_OF_POINTS))]
            print("Calibration started. Follow the blue dot with your eyes.")
            print("Let your head move naturally as it would during normal use.")
            print("(The model learns better from some natural head variation.)")

        if key == ord('q'):
            break

        if cv2.getWindowProperty('Calibration', cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()