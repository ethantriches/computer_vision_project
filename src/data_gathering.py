"""Gaze data gathering: webcam -> filtered 7D features at known screen points.

Run from the project root:
    python -m src.data_gathering            # 5x5 grid, 25 points
    python -m src.data_gathering --only-y   # only Y: 8 dots in the centre column
(or set `ONLY_Y = True` in the class). Besides the filtered 7D features, every recording also stores the
unfiltered raw landmarks, blendshapes and head transform of each frame (format_version 2), so that new
features can be tested without recording again. Only-Y files go to the same folder with the suffix `_y`
(data/raw_data/<NAME>/<NAME>_<n>_y.npz, numbered separately from the grid files) and carry `only_y=True`.

1. Asks for a name in CAPS (see `ask_output_path`) and picks the output file
   data/raw_data/<NAME>/<NAME>_<n>.npz.
2. Presents the calibration points in a RANDOMISED order and records every
   post-settle frame's feature vector. Nothing is averaged or fitted here:
   training and evaluation live in `src.training`.

Calibration points are shuffled on every run. With a fixed row-by-row order the
natural drift of the user's head as they scan the grid creates spurious
correlations between yaw/roll and screen_y; shuffling removes any feature's
systematic co-variation with time-in-session.

The raw 7D feature stream is filtered by a per-component One Euro Filter before
being stored, so landmark jitter is attenuated early.

Keys:
    s - start data gathering (all points are presented automatically)
    q - quit
"""

import os
import re
import time
import random

import cv2
import numpy as np

from src import utility
from src.landmarks import Landmarks
from src.gaze import extract_gaze_features_from_dict, FEATURE_DIM
from src.filters import MultiOneEuroFilter


class DataGathering:
    RAW_DATA_DIR = "data/raw_data"
    NAME_PATTERN = re.compile(r"([A-Z0-9]+)(?:_(\d+)(_Y)?)?")   # ETHAN, ETHAN_3 or ETHAN_3_Y (only-Y file)
    ONLY_Y_SUFFIX = "_y"   # only-Y recordings are saved as <NAME>_<n>_y.npz
    WINDOW_NAME = "Data gathering"

    FRAME_TO_SKIP = 25     # settle: OEF needs ~20 frames to converge after a jump
    FRAME_TO_COLLECT = 70  # frames stored per point

    # Default: 5x5 grid (fractions of the screen) - order is shuffled at runtime.
    GRID_POINTS = [[x, y] for y in (0.10, 0.30, 0.50, 0.70, 0.90)
                   for x in (0.10, 0.30, 0.50, 0.70, 0.90)]

    # Only-Y mode: 8 dots in the centre column, evenly spaced from 10% to 90% of the screen height.
    # Only the vertical coordinate changes, so the vertical gaze signal is isolated.
    ONLY_Y_POINTS = [[0.5, round(float(y), 4)] for y in np.linspace(0.10, 0.90, 8)]
    ONLY_Y = False         # toggle: True = only-Y mode (the --only-y flag also turns it on)

    COLLECT_BETA = 0.007   # input filter beta while collecting

    # Shown on the idle screen (see _draw_help).
    KEY_HELP = [
        ("s", "Start data gathering (follow the blue dot with your eyes)"),
        ("q", "Quit"),
        ("close window", "Quit"),
    ]

    def __init__(self, landmarks: Landmarks = None, output_path: str = None, only_y: bool = None):
        self.only_y = self.ONLY_Y if only_y is None else only_y
        self.points = self.ONLY_Y_POINTS if self.only_y else self.GRID_POINTS
        self.landmarks = landmarks if landmarks is not None else Landmarks()
        self.screen_width, self.screen_height = utility.get_screen_resolution()
        self.output_path = output_path

    # --- File naming -------------------------------------------------------

    @classmethod
    def _existing_file_idxs(cls, folder, base, suffix=""):
        """Indices n of the files <base>_n<suffix>.npz already present in `folder`."""
        if not os.path.isdir(folder):
            return []
        pattern = re.compile(rf"{re.escape(base)}_(\d+){re.escape(suffix)}\.npz")
        return [int(m.group(1)) for name in os.listdir(folder)
                if (m := pattern.fullmatch(name))]

    @staticmethod
    def _ask_yes_no(question):
        while True:
            answer = input(question + " ").strip().lower()
            if answer in ("y", "n"):
                return answer == "y"
            print("Please answer y or n.")

    @classmethod
    def ask_output_path(cls, only_y=False):
        """Prompt for a name and return the .npz path to write.

        * NAME      -> data/raw_data/NAME/NAME_<n>.npz, with n = (highest
          existing index) + 1, or 0 when the folder has no file yet.
        * NAME_<n>  -> that exact file. If it exists, confirm the overwrite;
          answering "n" returns to the name prompt.
        In only-Y mode the files get the suffix `_y` (NAME_<n>_y.npz) and are numbered on their own,
        independently of the grid files.
        """
        suffix = cls.ONLY_Y_SUFFIX if only_y else ""
        while True:
            raw = input("Enter your name in CAPS (e.g. ETHAN, or ETHAN_2 for a specific file): ")
            match = cls.NAME_PATTERN.fullmatch(raw.strip().upper())
            if match is None:
                print("Invalid name: use letters/digits only, optionally followed by _<number>.")
                continue

            base, explicit_idx = match.group(1), match.group(2)
            folder = os.path.join(cls.RAW_DATA_DIR, base)
            if explicit_idx is None:
                existing = cls._existing_file_idxs(folder, base, suffix)
                file_idx = max(existing) + 1 if existing else 0
            else:
                file_idx = int(explicit_idx)
                if file_idx in cls._existing_file_idxs(folder, base, suffix):
                    if not cls._ask_yes_no("The name is already taken. Proceed either way? y/n"):
                        continue
            return os.path.join(folder, f"{base}_{file_idx}{suffix}.npz")

    def save(self, point_idxs, samples, raw_records=None):
        """Write every collected frame with its point index and the point targets.

        `raw_records` (one tuple per frame, same order as `samples`) holds the UNFILTERED measurements
        (landmarks, blendshapes, head transform, timestamp, frame size). They let new features be
        computed offline from a recording; `samples` stays the filtered 7D vector the models use.
        """
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        extra = {}
        if raw_records:
            landmarks, blendshapes, transforms, timestamps, frame_sizes = zip(*raw_records)
            extra = dict(
                raw_landmarks=np.stack(landmarks).astype(np.float32),     # (N, 478, 3) normalised x, y, z
                blendshapes=np.stack(blendshapes).astype(np.float32),     # (N, 52), NaN if unavailable
                transforms=np.stack(transforms).astype(np.float32),       # (N, 4, 4) face -> camera
                timestamps=np.array(timestamps, dtype=np.float64),        # (N,) seconds (perf_counter)
                frame_size=np.array(frame_sizes[0]),                      # (2,) camera frame width, height
                format_version=np.array(2),
            )
        np.savez_compressed(
            self.output_path,
            **extra,
            samples=samples,                                  # (N, FEATURE_DIM) filtered features
            point_idxs=point_idxs,                            # (N,) index into the point list
            target_fractions=np.array(self.points),           # (n_points, 2) screen fractions
            screen_size=np.array([self.screen_width, self.screen_height]),
            only_y=np.array(self.only_y),                     # True = centre-column Y-only recording
        )
        print(f"Saved {len(samples)} frames to {self.output_path}")

    # --- Drawing -----------------------------------------------------------

    def _target_pixels(self):
        return np.array([[x * self.screen_width, y * self.screen_height]
                         for x, y in self.points], dtype=np.float32)

    def _draw_stimulus(self, canvas, target, display_idx, frame_count):
        total = self.FRAME_TO_SKIP + self.FRAME_TO_COLLECT
        phase = "SETTLE" if frame_count < self.FRAME_TO_SKIP else "COLLECT"
        target = (int(target[0]), int(target[1]))
        cv2.circle(canvas, target, 15, (255, 0, 0), -1)
        cv2.circle(canvas, target, 4, (255, 255, 255), -1)
        cv2.putText(
            canvas,
            f"Point {display_idx + 1}/{len(self.points)}  {phase} {frame_count}/{total}",
            (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2,
        )
        # Progress bar so the user can glance at the dot without reading text
        bar_width = int(self.screen_width * frame_count / total)
        bar_colour = (0, 180, 255) if phase == "SETTLE" else (0, 255, 100)
        cv2.rectangle(canvas, (0, self.screen_height - 8),
                      (bar_width, self.screen_height), bar_colour, -1)

    def _draw_help(self, canvas, face_found, status=None):
        """Idle screen: keyboard controls and live face status. Hidden while gathering."""
        x0, y = 80, 120
        white, grey = (255, 255, 255), (170, 170, 170)

        def put(text, scale, colour, thickness=2):
            nonlocal y
            cv2.putText(canvas, text, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness)
            y += int(55 * scale + 20)

        put("Gaze data gathering", 1.4, white, 3)
        put(f"Output: {self.output_path}", 0.7, grey)
        mode = "ONLY Y: centre column, " if self.only_y else ""
        put(f"{mode}{len(self.points)} points, random order", 0.7, grey)
        y += 20
        put("Controls", 1.0, white)
        for key, action in self.KEY_HELP:
            put(f"[{key}]  {action}", 0.8, grey)
        y += 20
        if face_found:
            put("Face detected - ready", 0.9, (0, 255, 100))
        else:
            put("No face detected - look at the camera", 0.9, (0, 100, 255))
        if status:
            put(status, 0.8, (0, 200, 255))

    # --- Main loop ---------------------------------------------------------

    def run(self):
        """Interactive session; saves the raw frames when all points are done."""
        if self.output_path is None:
            self.output_path = self.ask_output_path(only_y=self.only_y)

        cap = utility.open_camera()
        n_points = len(self.points)
        target_pixels = self._target_pixels()
        point_samples = [[] for _ in range(n_points)]
        point_raw = [[] for _ in range(n_points)]   # unfiltered landmarks etc., aligned with point_samples

        collect_filter = MultiOneEuroFilter(
            n=FEATURE_DIM, freq=30.0, mincutoff=1.0, beta=self.COLLECT_BETA,
        )

        gathering = False
        done = False
        display_idx = 0        # index into shuffled_order
        shuffled_order = []    # point indices in display order
        frame_count = 0
        total = self.FRAME_TO_SKIP + self.FRAME_TO_COLLECT
        status = None          # message shown on the idle screen

        cv2.namedWindow(self.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty(self.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)   # MUST match tracking
            canvas = np.zeros((self.screen_height, self.screen_width, 3), dtype=np.uint8)

            face = self.landmarks.detect(frame)
            raw_features = extract_gaze_features_from_dict(face)
            features = None
            if raw_features is not None:
                features = collect_filter(raw_features, timestamp=time.perf_counter())

            if gathering:
                point_idx = shuffled_order[display_idx]
                self._draw_stimulus(canvas, target_pixels[point_idx], display_idx, frame_count)

                if features is not None:
                    if frame_count < self.FRAME_TO_SKIP:
                        frame_count += 1
                    elif frame_count < total:
                        point_samples[point_idx].append(features.copy())
                        point_raw[point_idx].append((face["raw_landmarks"], face["blendshapes"],
                                                     face["transform"], time.perf_counter(), face["frame_size"]))
                        frame_count += 1
                    else:
                        display_idx += 1
                        frame_count = 0
                        collect_filter.reset()   # prevent cross-point OEF lag

                if display_idx == n_points:
                    gathering = False
                    done = True
                    point_idxs = np.concatenate([np.full(len(s), idx) for idx, s in enumerate(point_samples)])
                    self.save(point_idxs, np.concatenate([np.asarray(s) for s in point_samples]),
                              [record for records in point_raw for record in records])
                    status = f"Saved to {self.output_path}. Press 'q' to quit."
            else:
                self._draw_help(canvas, raw_features is not None, status)

            cv2.imshow(self.WINDOW_NAME, canvas)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('s') and not gathering and not done:
                gathering = True
                display_idx = 0
                frame_count = 0
                shuffled_order = list(range(n_points))
                random.shuffle(shuffled_order)
                point_samples = [[] for _ in range(n_points)]
                point_raw = [[] for _ in range(n_points)]
                collect_filter.reset()
                print("Data gathering started (randomised order).")
                print("Follow the blue dot. Small natural head movements are fine.")
                print(f"Display order: {[p + 1 for p in shuffled_order]}")

            if key == ord('q'):
                break
            if cv2.getWindowProperty(self.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Record gaze features at known screen points.")
    parser.add_argument("--only-y", action="store_true",
                        help="only-Y mode: 8 dots in the centre column (same as ONLY_Y = True)")
    DataGathering(only_y=True if parser.parse_args().only_y else None).run()
