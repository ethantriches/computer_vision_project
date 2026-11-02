"""Gaze calibration framework: webcam -> features -> screen position.

`Calibration` owns every piece of the pipeline:

    Landmarks  ->  7D features  ->  input OEF  ->  OLS  ->  output OEFs  ->  (x, y)

* `run()` presents calibration points, collects features and fits the model.
* `Calibration.load()` restores a saved model for tracking.
* `track()` runs one frame through the whole pipeline.

Run from the project root:  python -m src.calibration

Calibration points are presented in a RANDOMISED order on every run. With a
fixed row-by-row order the natural drift of the user's head as they scan the
grid creates spurious correlations between yaw/roll and screen_y; shuffling
removes any feature's systematic co-variation with time-in-session.

The raw 7D feature stream is filtered by a per-component One Euro Filter
BEFORE the per-point averaging, so landmark jitter is attenuated early and
the trim_mean only has to deal with residual noise.

Keys (during run()):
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
from src.landmarks import Landmarks
from src.gaze import extract_gaze_features_from_dict, FEATURE_DIM
from src.regression import OLS
from src.filters import MultiOneEuroFilter
from src.OneEuroFilter import OneEuroFilter


class Calibration:
    MODEL_PATH = "data/calibration/model.npz"
    FEATURES_PATH = "data/calibration/calibration_features.npy"

    FRAME_TO_SKIP = 25     # settle: OEF needs ~20 frames to converge after a jump
    FRAME_TO_COLLECT = 70  # more samples -> trim_mean is more stable

    # 5x5 grid (fractions of the screen) — order is shuffled at runtime.
    POINTS = [[x, y] for y in (0.10, 0.30, 0.50, 0.70, 0.90)
              for x in (0.10, 0.30, 0.50, 0.70, 0.90)]

    # Input filter beta differs between collecting and tracking (see run()).
    COLLECT_BETA = 0.007
    TRACK_BETA = 0.01

    # Output filters: Y is noisier (iris signal near the MediaPipe noise floor
    # at ~60 cm), so it is smoothed harder (lower mincutoff).
    #   mincutoff: lower = smoother during fixation
    #   beta:      higher = faster to follow saccades
    X_MINCUTOFF, X_BETA = 1.5, 0.02
    Y_MINCUTOFF, Y_BETA = 0.8, 0.015

    def __init__(self, model: OLS = None, landmarks: Landmarks = None):
        self.model = model if model is not None else OLS()
        self.landmarks = landmarks if landmarks is not None else Landmarks()
        self.screen_width, self.screen_height = utility.get_screen_resolution()

        self.feature_filter = MultiOneEuroFilter(
            n=FEATURE_DIM, freq=30.0, mincutoff=1.0, beta=self.TRACK_BETA,
        )
        self.filter_x = OneEuroFilter(freq=30.0, mincutoff=self.X_MINCUTOFF, beta=self.X_BETA)
        self.filter_y = OneEuroFilter(freq=30.0, mincutoff=self.Y_MINCUTOFF, beta=self.Y_BETA)

    @classmethod
    def load(cls, path: str = MODEL_PATH):
        """Build a ready-to-track Calibration from a saved model."""
        return cls(model=OLS.load(path))

    def save(self, path: str = MODEL_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)

    # --- Tracking ----------------------------------------------------------

    def track(self, frame, timestamp: float = None, clip: bool = False):
        """Run one (already flipped) BGR frame through the whole pipeline.

        Returns (face, position): `face` is the landmark dict (or None) and
        `position` is the smoothed (x, y) pixel tuple, or None when no usable
        features were found. With `clip`, the raw prediction is clamped to the
        screen before the output filters, avoiding windup on values the
        screen can never show.
        """
        timestamp = time.perf_counter() if timestamp is None else timestamp
        face = self.landmarks.detect(frame)
        raw_features = extract_gaze_features_from_dict(face)
        if raw_features is None:
            return face, None

        features = self.feature_filter(raw_features, timestamp=timestamp)
        mapped_x, mapped_y = self.model.predict(features)
        if clip:
            mapped_x = float(np.clip(mapped_x, 0, self.screen_width - 1))
            mapped_y = float(np.clip(mapped_y, 0, self.screen_height - 1))
        return face, (int(self.filter_x(mapped_x, timestamp=timestamp)),
                      int(self.filter_y(mapped_y, timestamp=timestamp)))

    def reset_output_filters(self):
        """Forget the last position (e.g. after the stimulus jumps)."""
        self.filter_x.reset()
        self.filter_y.reset()

    def reset_filters(self):
        self.feature_filter.reset()
        self.reset_output_filters()

    # --- Calibration -------------------------------------------------------

    def _target_pixels(self):
        return np.array([[x * self.screen_width, y * self.screen_height]
                         for x, y in self.POINTS], dtype=np.float32)

    def _draw_stimulus(self, canvas, target, display_idx, frame_count):
        total = self.FRAME_TO_SKIP + self.FRAME_TO_COLLECT
        phase = "SETTLE" if frame_count < self.FRAME_TO_SKIP else "COLLECT"
        target = (int(target[0]), int(target[1]))
        cv2.circle(canvas, target, 15, (255, 0, 0), -1)
        cv2.circle(canvas, target, 4, (255, 255, 255), -1)
        cv2.putText(
            canvas,
            f"Point {display_idx + 1}/{len(self.POINTS)}  {phase} {frame_count}/{total}",
            (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2,
        )
        # Progress bar so the user can glance at the dot without reading text
        bar_width = int(self.screen_width * frame_count / total)
        bar_colour = (0, 180, 255) if phase == "SETTLE" else (0, 255, 100)
        cv2.rectangle(canvas, (0, self.screen_height - 8),
                      (bar_width, self.screen_height), bar_colour, -1)

    def fit(self, feature_means, target_pixels):
        """Fit the model, print diagnostics/residuals, and persist everything."""
        print("\nCalibration samples collected. Fitting...")
        OLS.print_feature_diagnostics(feature_means, target_pixels)
        self.model.fit(feature_means, target_pixels)

        res_x, res_y, res_2d = self.model.residuals(feature_means, target_pixels)
        print(f"Per-point X residuals (px): {np.round(res_x, 1)}")
        print(f"Per-point Y residuals (px): {np.round(res_y, 1)}")
        print(f"Mean X residual : {res_x.mean():.1f} px | Max: {res_x.max():.1f} px")
        print(f"Mean Y residual : {res_y.mean():.1f} px | Max: {res_y.max():.1f} px")
        print(f"Mean 2D residual: {res_2d.mean():.1f} px | Max: {res_2d.max():.1f} px")
        print(f"X gain: slope={self.model.gain_x[0]:.3f}  intercept={self.model.gain_x[1]:.1f}")
        print(f"Y gain: slope={self.model.gain_y[0]:.3f}  intercept={self.model.gain_y[1]:.1f}")

        self.save()
        np.save(self.FEATURES_PATH, feature_means)
        print(f"Saved to {self.MODEL_PATH}")

    def run(self):
        """Interactive calibration session; fits and saves the model at the end."""
        os.makedirs(os.path.dirname(self.MODEL_PATH), exist_ok=True)
        cap = cv2.VideoCapture(0)

        n_points = len(self.POINTS)
        target_pixels = self._target_pixels()
        feature_means = np.zeros((n_points, FEATURE_DIM), dtype=np.float64)
        feature_samples = [[] for _ in range(n_points)]

        collect_filter = MultiOneEuroFilter(
            n=FEATURE_DIM, freq=30.0, mincutoff=1.0, beta=self.COLLECT_BETA,
        )

        calibrating = False
        display_idx = 0        # index into shuffled_order
        shuffled_order = []    # POINTS indices in display order
        frame_count = 0
        total = self.FRAME_TO_SKIP + self.FRAME_TO_COLLECT

        cv2.namedWindow('Calibration', cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty('Calibration', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)   # MUST match tracking
            canvas = np.zeros((self.screen_height, self.screen_width, 3), dtype=np.uint8)

            raw_features = extract_gaze_features_from_dict(self.landmarks.detect(frame))
            features = None
            if raw_features is not None:
                features = collect_filter(raw_features, timestamp=time.perf_counter())

            if calibrating:
                point_idx = shuffled_order[display_idx]
                self._draw_stimulus(canvas, target_pixels[point_idx], display_idx, frame_count)

                if features is not None:
                    if frame_count < self.FRAME_TO_SKIP:
                        frame_count += 1
                    elif frame_count < total:
                        feature_samples[point_idx].append(features.copy())
                        frame_count += 1
                    else:
                        samples = np.array(feature_samples[point_idx])
                        feature_means[point_idx] = trim_mean(samples, 0.1, axis=0)
                        display_idx += 1
                        frame_count = 0
                        collect_filter.reset()   # prevent cross-point OEF lag

                if display_idx == n_points:
                    calibrating = False
                    self.fit(feature_means, target_pixels)
                    self.reset_filters()

            cv2.imshow('Calibration', canvas)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('s') and not calibrating:
                calibrating = True
                display_idx = 0
                frame_count = 0
                shuffled_order = list(range(n_points))
                random.shuffle(shuffled_order)
                feature_means = np.zeros((n_points, FEATURE_DIM), dtype=np.float64)
                feature_samples = [[] for _ in range(n_points)]
                collect_filter.reset()
                print("Calibration started (randomised order).")
                print("Follow the blue dot. Small natural head movements are fine.")
                print(f"Display order: {[p + 1 for p in shuffled_order]}")

            if key == ord('q'):
                break
            if cv2.getWindowProperty('Calibration', cv2.WND_PROP_VISIBLE) < 1:
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    Calibration().run()
