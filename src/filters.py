"""Vector-valued wrapper around the One Euro Filter.

A single OneEuroFilter only handles scalar signals. Gaze features live in
R^7 and the mapped gaze point lives in R^2, so we keep one underlying
OneEuroFilter per component.
"""

import numpy as np
from src.OneEuroFilter import OneEuroFilter


class MultiOneEuroFilter:
    """Apply an independent OneEuroFilter to each component of a vector.

    Parameters follow the standard OEF recommendations: start with low
    `mincutoff` (smooths slow motion) and small `beta` (lets the cutoff
    rise when motion is fast). Tune them per use case.
    """

    def __init__(self, n: int,
                 freq: float = 30.0,
                 mincutoff: float = 1.0,
                 beta: float = 0.007,
                 dcutoff: float = 1.0):
        self._n = int(n)
        self._filters = [
            OneEuroFilter(freq=freq, mincutoff=mincutoff,
                          beta=beta, dcutoff=dcutoff)
            for _ in range(self._n)
        ]

    def __call__(self, values, timestamp=None):
        """Filter a length-n vector. Returns a numpy array."""
        values = np.asarray(values, dtype=np.float64).reshape(self._n)
        out = np.empty(self._n, dtype=np.float64)
        for i, f in enumerate(self._filters):
            out[i] = f(float(values[i]), timestamp)
        return out

    def reset(self):
        for f in self._filters:
            f.reset()

    def set_parameters(self, freq=None, mincutoff=None, beta=None, dcutoff=None):
        for f in self._filters:
            if freq is not None:
                f.setFrequency(freq)
            if mincutoff is not None:
                f.setMinCutoff(mincutoff)
            if beta is not None:
                f.setBeta(beta)
            if dcutoff is not None:
                f.setDerivateCutoff(dcutoff)