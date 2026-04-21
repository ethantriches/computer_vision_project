"""Gaze tracking main loop (2D prediction).

Run from the project root:  python main.py

Keys:
    q - quit
    d - toggle debug overlays on webcam preview
    s - toggle GATHERING_DATA (saves gaze trace to file)
    r - reset gathered log
    c - toggle CALIBRATION_TEST (cycles stimuli, measures 2D error)
    n - next stimulus in CALIBRATION_TEST mode
    f - toggle FIXATION_TEST (single centre fixation point)
"""

import os
import time
import cv2
import numpy as np

from src import utility, plots, statistics
from src.landmarks import make_landmarker, get_face_data
from src.gaze import (
    extract_gaze_features_from_dict, normalise_iris,
    calculate_pitch, calculate_yaw, FEATURE_DIM,
)
from src.regression import load_coefficients, apply_polynomial
from src.filters import MultiOneEuroFilter
from src.OneEuroFilter import OneEuroFilter


DEBUG = False
GATHERING_DATA = False
CALIBRATION_TEST = False
FIXATION_TEST = False
SKIP_FRAMES = 10
FRAME_GATHERING = 50

SCREEN_WIDTH, SCREEN_HEIGHT = utility.get_screen_resolution()

STIMULUS_SIZE = 30
FIXATION_POINT = (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)

# 2D stimulus grid now that both axes are predicted
STIMULUS_POSITIONS = [
    (int(SCREEN_WIDTH * 0.10), int(SCREEN_HEIGHT * 0.10)),
    (int(SCREEN_WIDTH * 0.50), int(SCREEN_HEIGHT * 0.10)),
    (int(SCREEN_WIDTH * 0.90), int(SCREEN_HEIGHT * 0.10)),
    (int(SCREEN_WIDTH * 0.10), int(SCREEN_HEIGHT * 0.50)),
    (int(SCREEN_WIDTH * 0.50), int(SCREEN_HEIGHT * 0.50)),
    (int(SCREEN_WIDTH * 0.90), int(SCREEN_HEIGHT * 0.50)),
    (int(SCREEN_WIDTH * 0.10), int(SCREEN_HEIGHT * 0.90)),
    (int(SCREEN_WIDTH * 0.50), int(SCREEN_HEIGHT * 0.90)),
    (int(SCREEN_WIDTH * 0.90), int(SCREEN_HEIGHT * 0.90)),
]

ERROR_THRESHOLD_PX = 200
SETTLE_FRAMES = 60


def main():
    cap = cv2.VideoCapture(0)
    landmarker = make_landmarker()

    model = load_coefficients("data/calibration/poly_coeffs.npz")

    global DEBUG, GATHERING_DATA, CALIBRATION_TEST, FIXATION_TEST

    log_position = []
    log_distance = []
    log_calibration = []
    log_fixation_distance = []
    log_fixation = []

    gathering_frame_count = 0
    current_stimulus = 0
    settle_frames_remaining = 0

    # Input-side filter: smooths the 7D raw feature vector before regression.
    feature_filter = MultiOneEuroFilter(
        n=FEATURE_DIM, freq=30.0, mincutoff=1.0, beta=0.01,
    )

    # Output-side filters: X and Y are separate because Y is noisier and
    # benefits from more aggressive smoothing (lower mincutoff).
    # At ~60 cm from a 30 cm tall monitor the Y iris signal amplitude is
    # ~±0.025 normalised units — right at the MediaPipe noise floor — so
    # we smooth harder to keep fixations still without sacrificing saccade
    # responsiveness (beta still lets cutoff rise when gaze moves fast).
    #
    #   mincutoff:  lower = smoother during slow movement / fixation
    #   beta:       higher = faster to track rapid movement (saccades)
    #
    # Tune X_BETA up if horizontal saccades feel sluggish.
    # Tune Y_MINCUTOFF down if the vertical dot bounces during fixation.
    X_MINCUTOFF, X_BETA = 1.5, 0.02
    Y_MINCUTOFF, Y_BETA = 0.8, 0.015

    oef_x = OneEuroFilter(freq=30.0, mincutoff=X_MINCUTOFF, beta=X_BETA)
    oef_y = OneEuroFilter(freq=30.0, mincutoff=Y_MINCUTOFF, beta=Y_BETA)

    cv2.namedWindow('Webcam', cv2.WINDOW_NORMAL)

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        # MUST match the flip used during calibration
        frame = cv2.flip(frame, 1)
        canvas = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)

        face = get_face_data(frame, landmarker)
        raw_features = extract_gaze_features_from_dict(face)

        px, py = None, None
        now = time.perf_counter()

        if raw_features is not None:
            # Step 1: filter raw features (pre-regression)
            filtered_features = feature_filter(raw_features, timestamp=now)
            # Step 2: map to screen
            mapped_x, mapped_y = apply_polynomial(filtered_features, model)
            # Step 3: filter output — X and Y smoothed independently
            smooth_x = oef_x(mapped_x, timestamp=now)
            smooth_y = oef_y(mapped_y, timestamp=now)
            px, py = int(smooth_x), int(smooth_y)

            if CALIBRATION_TEST and settle_frames_remaining == 0:
                target = STIMULUS_POSITIONS[current_stimulus]
                d = utility.gaze_distance(px, py, target[0], target[1])
                log_distance.append(d)
                log_calibration.append((px, py, target[0], target[1]))
                print(f"px={px}, py={py}, target={target}, dist={d:.1f}px")

            if FIXATION_TEST:
                d = utility.gaze_distance(px, py, FIXATION_POINT[0], FIXATION_POINT[1])
                log_fixation_distance.append(d)
                log_fixation.append((px, py, FIXATION_POINT[0], FIXATION_POINT[1]))

            if GATHERING_DATA:
                if SKIP_FRAMES <= gathering_frame_count < SKIP_FRAMES + FRAME_GATHERING:
                    log_position.append((px, py))
                elif gathering_frame_count == SKIP_FRAMES + FRAME_GATHERING:
                    os.makedirs("data/logs", exist_ok=True)
                    fname = f"data/logs/gaze_trace_{int(time.time())}.npy"
                    np.save(fname, np.array(log_position))
                    print(f"Saved {len(log_position)} samples to {fname}")
                    GATHERING_DATA = False
                    log_position = []
                    gathering_frame_count = 0
                gathering_frame_count += 1

            if DEBUG and face is not None:
                norm_L = normalise_iris(
                    face["left_iris"], face["lcL"], face["rcL"],
                    face["topL"], face["botL"],
                )
                norm_R = normalise_iris(
                    face["right_iris"], face["lcR"], face["rcR"],
                    face["topR"], face["botR"],
                )
                if norm_L is not None and norm_R is not None:
                    length = 50
                    yaw_L = calculate_yaw(norm_L[0])
                    pitch_L = calculate_pitch(norm_L[1])
                    yaw_R = calculate_yaw(norm_R[0])
                    pitch_R = calculate_pitch(norm_R[1])
                    end_L = (int(face["left_iris"][0] + length * np.sin(yaw_L)),
                             int(face["left_iris"][1] - length * np.sin(pitch_L)))
                    end_R = (int(face["right_iris"][0] + length * np.sin(yaw_R)),
                             int(face["right_iris"][1] - length * np.sin(pitch_R)))
                    cv2.arrowedLine(frame, face["left_iris"], end_L, (0, 0, 255), 2)
                    cv2.arrowedLine(frame, face["right_iris"], end_R, (0, 0, 255), 2)
                    cv2.circle(frame, face["left_iris"], 5, (0, 255, 0), -1)
                    cv2.circle(frame, face["right_iris"], 5, (0, 255, 0), -1)
                    # Print head pose for sanity-checking
                    cv2.putText(
                        frame,
                        f"yaw={np.degrees(face['yaw']):+.1f} "
                        f"pitch={np.degrees(face['pitch']):+.1f} "
                        f"roll={np.degrees(face['roll']):+.1f}",
                        (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    )

        if CALIBRATION_TEST:
            if settle_frames_remaining > 0:
                settle_frames_remaining -= 1
            target = STIMULUS_POSITIONS[current_stimulus]
            cv2.circle(canvas, target, STIMULUS_SIZE, (255, 0, 0), -1)
            cv2.circle(canvas, target, 4, (255, 255, 255), -1)
            cv2.putText(
                canvas,
                f"Stimulus {current_stimulus + 1}/{len(STIMULUS_POSITIONS)}  "
                f"(press 'n' for next, 'c' to finish)",
                (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2,
            )
            if settle_frames_remaining > 0:
                cv2.putText(
                    canvas,
                    f"Settling... {settle_frames_remaining}",
                    (40, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2,
                )
            elif px is not None:
                cv2.circle(canvas, (px, py), 8, (0, 255, 0), -1)

            cv2.namedWindow('Calibration Test', cv2.WND_PROP_FULLSCREEN)
            cv2.setWindowProperty(
                'Calibration Test', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN,
            )
            cv2.imshow('Calibration Test', canvas)
        else:
            try:
                if cv2.getWindowProperty('Calibration Test', cv2.WND_PROP_VISIBLE) >= 1:
                    cv2.destroyWindow('Calibration Test')
            except cv2.error:
                pass

        if FIXATION_TEST:
            cv2.circle(canvas, FIXATION_POINT, STIMULUS_SIZE, (255, 0, 0), -1)
            cv2.circle(canvas, FIXATION_POINT, 4, (255, 255, 255), -1)
            cv2.putText(
                canvas,
                "Fixation test  (press 'f' to finish)",
                (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2,
            )
            if px is not None:
                cv2.circle(canvas, (px, py), 8, (0, 255, 0), -1)

            cv2.namedWindow('Fixation Test', cv2.WND_PROP_FULLSCREEN)
            cv2.setWindowProperty(
                'Fixation Test', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN,
            )
            cv2.imshow('Fixation Test', canvas)
        else:
            try:
                if cv2.getWindowProperty('Fixation Test', cv2.WND_PROP_VISIBLE) >= 1:
                    cv2.destroyWindow('Fixation Test')
            except cv2.error:
                pass

        cv2.imshow('Webcam', frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        if key == ord('d'):
            DEBUG = not DEBUG
            print(f"DEBUG mode: {DEBUG}")
        if key == ord('s'):
            GATHERING_DATA = not GATHERING_DATA
            gathering_frame_count = 0
            if GATHERING_DATA:
                log_position = []
            print(f"GATHERING_DATA mode: {GATHERING_DATA}")
        if key == ord('r'):
            log_position = []
            log_distance = []
            log_calibration = []
            log_fixation_distance = []
            log_fixation = []
            feature_filter.reset()
            oef_x.reset()
            oef_y.reset()
            print("Logs and filters reset.")
        if key == ord('n') and CALIBRATION_TEST:
            current_stimulus = (current_stimulus + 1) % len(STIMULUS_POSITIONS)
            settle_frames_remaining = SETTLE_FRAMES
            oef_x.reset()  # avoid dragging the last stimulus's value
            oef_y.reset()
            print(f"Advanced to stimulus {current_stimulus + 1}")
        if key == ord('c'):
            CALIBRATION_TEST = not CALIBRATION_TEST
            if not CALIBRATION_TEST and log_distance:
                err_rate = statistics.compute_error_rate(
                    log_distance, threshold=ERROR_THRESHOLD_PX
                )
                mean_err = statistics.compute_mean_error(log_distance)
                median_err = float(np.median(log_distance))
                print(f"Samples: {len(log_distance)}")
                print(f"Mean 2D error: {mean_err:.1f} px")
                print(f"Median 2D error: {median_err:.1f} px")
                print(f"Error rate (> {ERROR_THRESHOLD_PX}px): {err_rate:.1f}%")

                arr = np.array(log_calibration, dtype=np.float64)
                pred_x, pred_y = arr[:, 0], arr[:, 1]
                targ_x, targ_y = arr[:, 2], arr[:, 3]
                for name, pred, targ in (("X", pred_x, targ_x),
                                          ("Y", pred_y, targ_y)):
                    slope, intercept = np.polyfit(targ, pred, 1)
                    ss_res = np.sum((pred - (slope * targ + intercept)) ** 2)
                    ss_tot = np.sum((pred - pred.mean()) ** 2)
                    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
                    print(f"{name}: slope={slope:.3f} (ideal 1.0)  "
                          f"intercept={intercept:.1f}  R^2={r2:.3f}")

                ts = int(time.time())
                plots.plot_calibration_error_data(
                    log_distance, threshold=ERROR_THRESHOLD_PX,
                    save_path=f"calibration_error_{ts}.png",
                )
                plots.plot_gaze_scatter(
                    log_calibration, STIMULUS_POSITIONS,
                    save_path=f"calibration_scatter_{ts}.png",
                )
                log_distance = []
                log_calibration = []
                current_stimulus = 0
            print(f"CALIBRATION_TEST mode: {CALIBRATION_TEST}")
        if key == ord('f'):
            FIXATION_TEST = not FIXATION_TEST
            if not FIXATION_TEST and log_fixation_distance:
                err_rate = statistics.compute_error_rate(
                    log_fixation_distance, threshold=ERROR_THRESHOLD_PX
                )
                mean_err = statistics.compute_mean_error(log_fixation_distance)
                median_err = float(np.median(log_fixation_distance))
                print(f"Fixation samples: {len(log_fixation_distance)}")
                print(f"Mean 2D error: {mean_err:.1f} px")
                print(f"Median 2D error: {median_err:.1f} px")
                print(f"Error rate (> {ERROR_THRESHOLD_PX}px): {err_rate:.1f}%")
                ts = int(time.time())
                plots.plot_calibration_error_data(
                    log_fixation_distance, threshold=ERROR_THRESHOLD_PX,
                    save_path=f"fixation_error_{ts}.png",
                )
                plots.plot_KDE(
                    log_fixation_distance,
                    save_path=f"fixation_kde_{ts}.png",
                )
                plots.plot_gaze_scatter(
                    log_fixation, [FIXATION_POINT],
                    save_path=f"fixation_scatter_{ts}.png",
                )
                fix_arr = np.array(log_fixation, dtype=np.float64)
                plots.plot_residual_error_x(
                    fix_arr[:, 2], fix_arr[:, 0],
                    save_path=f"fixation_residual_x_{ts}.png",
                )
                plots.plot_residual_error_y(
                    fix_arr[:, 3], fix_arr[:, 1],
                    save_path=f"fixation_residual_y_{ts}.png",
                )
                log_fixation_distance = []
                log_fixation = []
            print(f"FIXATION_TEST mode: {FIXATION_TEST}")

        if cv2.getWindowProperty('Webcam', cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()