"""Inference pipeline: webcam frame -> features -> trained model -> screen position.

    Landmarks  ->  7D features  ->  input OEF  ->  model  ->  output OEFs  ->  (x, y)

* `GazePipeline.load()` restores a model trained by `src.training`.
* `track()` runs one frame through the whole pipeline.

Data collection lives in `src.data_gathering`, training in `src.training`.
"""

import os
import time

import numpy as np

from src import utility
from src.landmarks import Landmarks
from src.gaze import FEATURE_DIM
from src.features import features_from_face
from src.regression import OLS
from src.NeuralNetwork import MLPRegressor
from src.filters import MultiOneEuroFilter
from src.OneEuroFilter import OneEuroFilter


class GazePipeline:
    # Selectable feature -> screen models: "ols" (polynomial least squares) or "mlp".
    MODEL_CLASSES = {"ols": OLS, "mlp": MLPRegressor}
    MODEL_PATHS = {"ols": "data/calibration/model.npz",
                   "mlp": "data/calibration/model_mlp.pt"}

    TRACK_BETA = 0.01

    # Output filters: Y is noisier (iris signal near the MediaPipe noise floor
    # at ~60 cm), so it is smoothed harder (lower mincutoff).
    #   mincutoff: lower = smoother during fixation
    #   beta:      higher = faster to follow saccades
    X_MINCUTOFF, X_BETA = 1.5, 0.02
    Y_MINCUTOFF, Y_BETA = 0.8, 0.015

    def __init__(self, model=None, landmarks: Landmarks = None, model_type: str = "ols"):
        if model_type not in self.MODEL_CLASSES:
            raise ValueError(f"model_type must be one of {list(self.MODEL_CLASSES)}, got {model_type!r}.")
        self.model_type = model_type
        self.model_path = self.MODEL_PATHS[model_type]
        self.model = model if model is not None else self.MODEL_CLASSES[model_type]()
        self.landmarks = landmarks if landmarks is not None else Landmarks()
        self.feature_set = getattr(self.model, "feature_set", "v1")   # must match how the model was trained
        self.screen_width, self.screen_height = utility.get_screen_resolution()

        self.feature_filter = MultiOneEuroFilter(
            n=FEATURE_DIM, freq=30.0, mincutoff=1.0, beta=self.TRACK_BETA,
        )
        self.filter_x = OneEuroFilter(freq=30.0, mincutoff=self.X_MINCUTOFF, beta=self.X_BETA)
        self.filter_y = OneEuroFilter(freq=30.0, mincutoff=self.Y_MINCUTOFF, beta=self.Y_BETA)

    @classmethod
    def load(cls, model_type: str = "ols", path: str = None):
        """Build a ready-to-track pipeline from a saved model of `model_type`."""
        path = path or cls.MODEL_PATHS[model_type]
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Run `python -m src.training` first.")
        return cls(model=cls.MODEL_CLASSES[model_type].load(path), model_type=model_type)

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
        raw_features = features_from_face(face, self.feature_set)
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
