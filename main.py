"""Gaze tracking main loop.

Run from the project root:  python main.py

Keys:
    q - quit
    d - toggle debug overlays on webcam preview
    s - toggle GATHERING_DATA (saves gaze trace to file)
    r - reset gathered log
    c - toggle CALIBRATION_TEST (cycles stimuli and measures error)
    n - next stimulus in CALIBRATION_TEST mode
    f - toggle FIXATION_TEST (single centre fixation point)

Pipeline:
    frame -> MediaPipe -> iris landmarks + head pose angles
           -> OneEuro filter on iris coords AND on head pose angles
              (filters must match calibration exactly)
           -> extract 7D feature (lx, ly, rx, ry, yaw, pitch, roll)
           -> ridge model -> raw screen_x
           -> I-VT fixation snap -> output_x
"""

import os
import time
import cv2
import numpy as np

from src import utility, plots, statistics
from src.landmarks import make_landmarker, get_iris_positions
from src.gaze import extract_gaze_features, normalise_iris, calculate_pitch, calculate_yaw
from src.regression import load_model, apply_ridge
from src.OneEuroFilter import OneEuroFilter


# OneEuro filter parameters (must match calibration.py).
FREQ = 30.0              # initial estimate; filter self-corrects from timestamps
MIN_CUTOFF = 1.0
BETA = 0.007

# Iris coordinate filters (2 per eye = 4 total).
filt_left_x  = OneEuroFilter(freq=FREQ, mincutoff=MIN_CUTOFF, beta=BETA)
filt_left_y  = OneEuroFilter(freq=FREQ, mincutoff=MIN_CUTOFF, beta=BETA)
filt_right_x = OneEuroFilter(freq=FREQ, mincutoff=MIN_CUTOFF, beta=BETA)
filt_right_y = OneEuroFilter(freq=FREQ, mincutoff=MIN_CUTOFF, beta=BETA)
# Head pose filters — MUST be present so runtime features match calibration.
filt_yaw   = OneEuroFilter(freq=FREQ, mincutoff=MIN_CUTOFF, beta=BETA)
filt_pitch = OneEuroFilter(freq=FREQ, mincutoff=MIN_CUTOFF, beta=BETA)
filt_roll  = OneEuroFilter(freq=FREQ, mincutoff=MIN_CUTOFF, beta=BETA)


DEBUG = False
GATHERING_DATA = False
CALIBRATION_TEST = False
FIXATION_TEST = False
SKIP_FRAMES = 10
FRAME_GATHERING = 50

SCREEN_WIDTH, SCREEN_HEIGHT = utility.get_screen_resolution()

STIMULUS_SIZE = 30
FIXATION_POINT = (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)
STIMULUS_POSITIONS = [
    (int(SCREEN_WIDTH * 0.10), SCREEN_HEIGHT // 2),
    (int(SCREEN_WIDTH * 0.30), SCREEN_HEIGHT // 2),
    (int(SCREEN_WIDTH * 0.50), SCREEN_HEIGHT // 2),
    (int(SCREEN_WIDTH * 0.70), SCREEN_HEIGHT // 2),
    (int(SCREEN_WIDTH * 0.90), SCREEN_HEIGHT // 2),
]

ERROR_THRESHOLD_PX = 200
SETTLE_FRAMES = 60
IVT_VELOCITY_THRESHOLD = 40  # px/frame — below this is a fixation
FIXATION_COUNT_CAP = 60      # keep running mean responsive on long fixations


def main():
    cap = cv2.VideoCapture(0)
    landmarker = make_landmarker()

    model = load_model("data/calibration/poly_coeffs.npz")

    global DEBUG, GATHERING_DATA, CALIBRATION_TEST, FIXATION_TEST

    log_position = []
    log_distance = []
    log_calibration = []
    log_fixation_distance = []
    log_fixation = []

    gathering_frame_count = 0
    current_stimulus = 0
    settle_frames_remaining = 0

    prev_x = None
    fixation_sum = 0.0
    fixation_count = 0

    cv2.namedWindow('Webcam', cv2.WINDOW_NORMAL)

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        # MUST match the flip used during calibration
        frame = cv2.flip(frame, 1)

        canvas = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)

        (left, right,
         lcL, rcL, lcR, rcR,
         topL, botL, topR, botR,
         yaw, pitch, roll) = get_iris_positions(frame, landmarker)

        px, py = None, None

        if left is not None and right is not None and yaw is not None:
            t = time.time()
            # Filter iris pixel coordinates.
            left  = (filt_left_x (left[0],  t), filt_left_y (left[1],  t))
            right = (filt_right_x(right[0], t), filt_right_y(right[1], t))

            gaze_feats = extract_gaze_features(
                left, right, lcL, rcL, lcR, rcR, topL, botL, topR, botR
            )
            features = None
            if gaze_feats is not None:
                # Filter head pose angles to match calibration's processing.
                f_yaw   = filt_yaw  (yaw,   t)
                f_pitch = filt_pitch(pitch, t)
                f_roll  = filt_roll (roll,  t)
                features = np.append(gaze_feats, [f_yaw, f_pitch, f_roll])

            if features is not None:
                raw_x = apply_ridge(features, model)

                # I-VT fixation snap: smooth the output when the gaze is
                # nearly stationary, pass through during saccades.
                velocity = abs(raw_x - prev_x) if prev_x is not None else 0.0
                prev_x = raw_x
                if velocity < IVT_VELOCITY_THRESHOLD:
                    fixation_sum += raw_x
                    fixation_count = min(fixation_count + 1, FIXATION_COUNT_CAP)
                    # Running mean with capped count -> responds to drift in long fixations.
                    if fixation_count >= FIXATION_COUNT_CAP:
                        fixation_sum = fixation_sum * (FIXATION_COUNT_CAP - 1) / FIXATION_COUNT_CAP + raw_x
                    output_x = fixation_sum / fixation_count
                else:
                    fixation_sum = raw_x
                    fixation_count = 1
                    output_x = raw_x

                px, py = int(output_x), SCREEN_HEIGHT // 2

                if CALIBRATION_TEST and settle_frames_remaining == 0:
                    target = STIMULUS_POSITIONS[current_stimulus]
                    d = abs(px - target[0])
                    log_distance.append(d)
                    log_calibration.append((px, py, target[0], target[1]))
                    print(f"px={px}, py={py}, target={target}, distance={d:.1f}px")

                if FIXATION_TEST:
                    d = abs(px - FIXATION_POINT[0])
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

                if DEBUG:
                    norm_L = normalise_iris(left, lcL, rcL, topL, botL)
                    norm_R = normalise_iris(right, lcR, rcR, topR, botR)
                    if norm_L is not None and norm_R is not None:
                        length = 50
                        yaw_L = calculate_yaw(norm_L[0])
                        pitch_L = calculate_pitch(norm_L[1])
                        yaw_R = calculate_yaw(norm_R[0])
                        pitch_R = calculate_pitch(norm_R[1])
                        end_L = (int(left[0] + length * np.sin(yaw_L)),
                                 int(left[1] - length * np.sin(pitch_L)))
                        end_R = (int(right[0] + length * np.sin(yaw_R)),
                                 int(right[1] - length * np.sin(pitch_R)))
                        left_pt  = (int(left[0]),  int(left[1]))
                        right_pt = (int(right[0]), int(right[1]))
                        cv2.arrowedLine(frame, left_pt,  end_L, (0, 0, 255), 2)
                        cv2.arrowedLine(frame, right_pt, end_R, (0, 0, 255), 2)
                        cv2.circle(frame, left_pt,  5, (0, 255, 0), -1)
                        cv2.circle(frame, right_pt, 5, (0, 255, 0), -1)

        # Head pose overlay on the webcam view (small, bottom-left).
        if yaw is not None and DEBUG:
            cv2.putText(frame,
                        f"Y {np.degrees(yaw):+5.1f}  "
                        f"P {np.degrees(pitch):+5.1f}  "
                        f"R {np.degrees(roll):+5.1f}",
                        (10, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 220, 255), 1)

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
                'Calibration Test',
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN,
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
                'Fixation Test',
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN,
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
            print("Logs reset.")
        if key == ord('n') and CALIBRATION_TEST:
            current_stimulus = (current_stimulus + 1) % len(STIMULUS_POSITIONS)
            settle_frames_remaining = SETTLE_FRAMES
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
                print(f"Mean error: {mean_err:.1f} px")
                print(f"Median error: {median_err:.1f} px")
                print(f"Error rate (> {ERROR_THRESHOLD_PX}px): {err_rate:.1f}%")
                arr = np.array(log_calibration, dtype=np.float64)
                pred_x = arr[:, 0]
                targ_x = arr[:, 2]
                slope, intercept = np.polyfit(targ_x, pred_x, 1)
                ss_res = np.sum((pred_x - (slope * targ_x + intercept)) ** 2)
                ss_tot = np.sum((pred_x - pred_x.mean()) ** 2)
                r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
                print(f"Predicted-vs-target slope: {slope:.3f}  (ideal = 1.0)")
                print(f"Predicted-vs-target intercept: {intercept:.1f} px")
                print(f"R^2: {r_squared:.3f}")
                plots.plot_calibration_error_data(
                    log_distance, threshold=ERROR_THRESHOLD_PX,
                )
                plots.plot_gaze_scatter(log_calibration, STIMULUS_POSITIONS)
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
                print(f"Mean error: {mean_err:.1f} px")
                print(f"Median error: {median_err:.1f} px")
                print(f"Error rate (> {ERROR_THRESHOLD_PX}px): {err_rate:.1f}%")
                plots.plot_calibration_error_data(
                    log_fixation_distance, threshold=ERROR_THRESHOLD_PX,
                )
                plots.plot_KDE(log_fixation_distance)
                plots.plot_gaze_scatter(log_fixation, [FIXATION_POINT])
                log_fixation_distance = []
                log_fixation = []
            print(f"FIXATION_TEST mode: {FIXATION_TEST}")

        if cv2.getWindowProperty('Webcam', cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()