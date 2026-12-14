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
from src.gaze_pipeline import GazePipeline
from src.gaze import draw_debug_overlay


class GazeTracker:
    SKIP_FRAMES = 10
    FRAME_GATHERING = 50
    STIMULUS_SIZE = 30
    ERROR_THRESHOLD_PX = 200
    SETTLE_FRAMES = 60

    def __init__(self, pipeline: GazePipeline):
        self.pipeline = pipeline
        self.screen_width = pipeline.screen_width
        self.screen_height = pipeline.screen_height

        self.fixation_point = (self.screen_width // 2, self.screen_height // 2)
        # 3x3 stimulus grid
        self.stimulus_positions = [
            (int(self.screen_width * x), int(self.screen_height * y))
            for y in (0.10, 0.50, 0.90) for x in (0.10, 0.50, 0.90)
        ]

        self.debug = False
        self.gathering_data = False
        self.calibration_test = False
        self.fixation_test = False

        self.gathering_frame_count = 0
        self.current_stimulus = 0
        self.settle_frames_remaining = 0

        self.log_position = []
        self.log_distance = []
        self.log_calibration = []
        self.log_fixation_distance = []
        self.log_fixation = []

    # Shown on the idle webcam preview: (key, description, attribute holding its ON/OFF state).
    KEY_HELP = [
        ("d", "Debug overlay", "debug"),
        ("s", "Save gaze trace to file", "gathering_data"),
        ("r", "Reset logs and filters", None),
        ("c", "Calibration test (3x3 stimuli)", "calibration_test"),
        ("n", "Next stimulus (in calibration test)", None),
        ("f", "Fixation test (centre point)", "fixation_test"),
        ("q", "Quit", None),
    ]

    # --- Per-frame logging -------------------------------------------------

    def _log_calibration_test(self, px, py):
        if self.settle_frames_remaining > 0:
            return
        target = self.stimulus_positions[self.current_stimulus]
        dist = utility.gaze_distance(px, py, target[0], target[1])
        self.log_distance.append(dist)
        self.log_calibration.append((px, py, target[0], target[1]))
        print(f"px={px}, py={py}, target={target}, dist={dist:.1f}px")

    def _log_fixation_test(self, px, py):
        dist = utility.gaze_distance(px, py, *self.fixation_point)
        self.log_fixation_distance.append(dist)
        self.log_fixation.append((px, py, *self.fixation_point))

    def _log_gathering(self, px, py):
        end = self.SKIP_FRAMES + self.FRAME_GATHERING
        if self.SKIP_FRAMES <= self.gathering_frame_count < end:
            self.log_position.append((px, py))
        elif self.gathering_frame_count == end:
            os.makedirs("data/logs", exist_ok=True)
            fname = f"data/logs/gaze_trace_{int(time.time())}.npy"
            np.save(fname, np.array(self.log_position))
            print(f"Saved {len(self.log_position)} samples to {fname}")
            self.gathering_data = False
            self.log_position = []
            self.gathering_frame_count = 0
        self.gathering_frame_count += 1

    # --- Drawing -----------------------------------------------------------

    def _draw_stimulus(self, canvas, centre, message, gaze_pos, extra_text=None):
        cv2.circle(canvas, centre, self.STIMULUS_SIZE, (255, 0, 0), -1)
        cv2.circle(canvas, centre, 4, (255, 255, 255), -1)
        cv2.putText(canvas, message, (40, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
        if extra_text is not None:
            cv2.putText(canvas, extra_text, (40, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
        elif gaze_pos is not None:
            cv2.circle(canvas, gaze_pos, 8, (0, 255, 0), -1)

    def _draw_help(self, frame, gaze_pos):
        """Controls panel over the webcam preview. Hidden while a test is running."""
        height, width = frame.shape[:2]
        line_height = 26
        n_lines = len(self.KEY_HELP) + 4
        panel_width = min(width, 470)
        panel_height = min(height, 20 + n_lines * line_height)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (panel_width, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        y = 28

        def put(text, colour, scale=0.55):
            nonlocal y
            cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)
            y += line_height

        put(f"Gaze tracker   model: {self.pipeline.model_type.upper()}", (255, 255, 255), 0.65)
        put("Controls", (170, 170, 170))
        for key, description, state_attr in self.KEY_HELP:
            if state_attr is None:
                put(f"[{key}] {description}", (200, 200, 200))
            else:
                is_on = getattr(self, state_attr)
                put(f"[{key}] {description}: {'ON' if is_on else 'off'}",
                    (0, 255, 100) if is_on else (200, 200, 200))
        if gaze_pos is not None:
            put("Face detected - tracking", (0, 255, 100))
        else:
            put("No face detected - look at the camera", (0, 100, 255))

    @staticmethod
    def _show_fullscreen(name, canvas):
        cv2.namedWindow(name, cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(name, canvas)

    @staticmethod
    def _close_window(name):
        try:
            if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1:
                cv2.destroyWindow(name)
        except cv2.error:
            pass

    def _render_test_windows(self, canvas, gaze_pos):
        if self.calibration_test:
            if self.settle_frames_remaining > 0:
                self.settle_frames_remaining -= 1
            self._draw_stimulus(
                canvas, self.stimulus_positions[self.current_stimulus],
                f"Stimulus {self.current_stimulus + 1}/{len(self.stimulus_positions)}  "
                f"(press 'n' for next, 'c' to finish)",
                gaze_pos,
                f"Settling... {self.settle_frames_remaining}"
                if self.settle_frames_remaining > 0 else None,
            )
            self._show_fullscreen('Calibration Test', canvas)
        else:
            self._close_window('Calibration Test')

        if self.fixation_test:
            self._draw_stimulus(canvas, self.fixation_point,
                                "Fixation test  (press 'f' to finish)", gaze_pos)
            self._show_fullscreen('Fixation Test', canvas)
        else:
            self._close_window('Fixation Test')

    # --- Reports -----------------------------------------------------------

    def _print_error_summary(self, label, distances):
        err_rate = statistics.compute_error_rate(distances, threshold=self.ERROR_THRESHOLD_PX)
        print(f"{label}: {len(distances)}")
        print(f"Mean 2D error: {statistics.compute_mean_error(distances):.1f} px")
        print(f"Median 2D error: {float(np.median(distances)):.1f} px")
        print(f"Error rate (> {self.ERROR_THRESHOLD_PX}px): {err_rate:.1f}%")

    def _finish_calibration_test(self):
        self._print_error_summary("Samples", self.log_distance)

        arr = np.array(self.log_calibration, dtype=np.float64)
        for name, pred, targ in (("X", arr[:, 0], arr[:, 2]),
                                 ("Y", arr[:, 1], arr[:, 3])):
            slope, intercept = np.polyfit(targ, pred, 1)
            ss_res = np.sum((pred - (slope * targ + intercept)) ** 2)
            ss_tot = np.sum((pred - pred.mean()) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            print(f"{name}: slope={slope:.3f} (ideal 1.0)  "
                  f"intercept={intercept:.1f}  R^2={r2:.3f}")

        ts = int(time.time())
        plots.plot_calibration_error_data(
            self.log_distance, threshold=self.ERROR_THRESHOLD_PX,
            save_path=f"calibration_error_{ts}.png",
        )
        plots.plot_gaze_scatter(
            self.log_calibration, self.stimulus_positions,
            save_path=f"calibration_scatter_{ts}.png",
        )
        self.log_distance = []
        self.log_calibration = []
        self.current_stimulus = 0

    def _finish_fixation_test(self):
        self._print_error_summary("Fixation samples", self.log_fixation_distance)

        ts = int(time.time())
        plots.plot_calibration_error_data(
            self.log_fixation_distance, threshold=self.ERROR_THRESHOLD_PX,
            save_path=f"fixation_error_{ts}.png",
        )
        plots.plot_KDE(self.log_fixation_distance, save_path=f"fixation_kde_{ts}.png")
        plots.plot_gaze_scatter(
            self.log_fixation, [self.fixation_point],
            save_path=f"fixation_scatter_{ts}.png",
        )
        fix_arr = np.array(self.log_fixation, dtype=np.float64)
        plots.plot_residual_error_x(
            fix_arr[:, 2], fix_arr[:, 0], save_path=f"fixation_residual_x_{ts}.png",
        )
        plots.plot_residual_error_y(
            fix_arr[:, 3], fix_arr[:, 1], save_path=f"fixation_residual_y_{ts}.png",
        )
        self.log_fixation_distance = []
        self.log_fixation = []

    # --- Keys --------------------------------------------------------------

    def _handle_key(self, key) -> bool:
        """Apply a keypress. Returns False when the loop should stop."""
        if key == ord('q'):
            return False
        if key == ord('d'):
            self.debug = not self.debug
            print(f"DEBUG mode: {self.debug}")
        if key == ord('s'):
            self.gathering_data = not self.gathering_data
            self.gathering_frame_count = 0
            if self.gathering_data:
                self.log_position = []
            print(f"GATHERING_DATA mode: {self.gathering_data}")
        if key == ord('r'):
            self.log_position = []
            self.log_distance = []
            self.log_calibration = []
            self.log_fixation_distance = []
            self.log_fixation = []
            self.pipeline.reset_filters()
            print("Logs and filters reset.")
        if key == ord('n') and self.calibration_test:
            self.current_stimulus = (self.current_stimulus + 1) % len(self.stimulus_positions)
            self.settle_frames_remaining = self.SETTLE_FRAMES
            self.pipeline.reset_output_filters()   # avoid dragging the last stimulus's value
            print(f"Advanced to stimulus {self.current_stimulus + 1}")
        if key == ord('c'):
            self.calibration_test = not self.calibration_test
            if not self.calibration_test and self.log_distance:
                self._finish_calibration_test()
            print(f"CALIBRATION_TEST mode: {self.calibration_test}")
        if key == ord('f'):
            self.fixation_test = not self.fixation_test
            if not self.fixation_test and self.log_fixation_distance:
                self._finish_fixation_test()
            print(f"FIXATION_TEST mode: {self.fixation_test}")
        return True

    # --- Main loop ---------------------------------------------------------

    def run(self):
        cap = utility.open_camera()
        cv2.namedWindow('Webcam', cv2.WINDOW_NORMAL)

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)   # MUST match the flip used during calibration
            canvas = np.zeros((self.screen_height, self.screen_width, 3), dtype=np.uint8)

            face, gaze_pos = self.pipeline.track(frame)

            if gaze_pos is not None:
                px, py = gaze_pos
                if self.calibration_test:
                    self._log_calibration_test(px, py)
                if self.fixation_test:
                    self._log_fixation_test(px, py)
                if self.gathering_data:
                    self._log_gathering(px, py)
            if self.debug:
                draw_debug_overlay(frame, face)
            if not (self.calibration_test or self.fixation_test):
                self._draw_help(frame, gaze_pos)

            self._render_test_windows(canvas, gaze_pos)
            cv2.imshow('Webcam', frame)

            if not self._handle_key(cv2.waitKey(1) & 0xFF):
                break
            if cv2.getWindowProperty('Webcam', cv2.WND_PROP_VISIBLE) < 1:
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(GazePipeline.MODEL_CLASSES), default="ols",
                        help="which trained model to load (default: ols)")
    GazeTracker(GazePipeline.load(parser.parse_args().model)).run()
