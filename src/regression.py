"""Gaze-to-screen regression (2D), ordinary least squares on polynomial terms.

X and Y are fitted independently, each from the raw features that physically
drive that axis:

    X model  ->  lx, rx, yaw      (iris horizontal offsets + head yaw)
    Y model  ->  ry, pitch        (right iris vertical offset + head pitch)

Per-axis feature choices come from diagnostics on this hardware setup:
* ly has essentially zero vertical variance (std ~ 0.003) and only adds noise.
* pitch is the primary Y signal; ry is a weak but genuine anchor.
* yaw is excluded from Y: it spuriously correlated with Y under row-by-row
  calibration order (fixed by randomising the order).
* roll projects equally onto both axes and is excluded from both.

The selected features are standardised (statistics learned at fit time and
stored in the model), expanded into all monomials up to `degree`, and solved
with a light ridge penalty. A final 1-D linear gain correction per axis
absorbs any residual systematic compression or offset.
"""

from itertools import combinations_with_replacement

import numpy as np


class OLS:
    """Polynomial least-squares map from a 7D gaze feature vector to (x, y) px.

    Args:
        degree: polynomial degree n of the expansion (1 = linear).
        ridge:  Tikhonov (L2) penalty; the intercept is never penalised.
        lasso:  L1 penalty (sklearn objective 1/(2n) |y - Xw|^2 + lasso |w|_1, intercept not penalised).
                When > 0 it replaces the ridge solve; 0 = off (default).
    """

    FEATURE_NAMES = ("lx", "ly", "rx", "ry", "yaw", "pitch", "roll")
    X_FEATURE_IDXS = (0, 2, 4)   # lx, rx, yaw
    Y_FEATURE_IDXS = (3, 5)      # ry, pitch

    def __init__(self, degree: int = 1, ridge: float = 1e-3, lasso: float = 0.0):
        if degree < 1:
            raise ValueError(f"degree must be >= 1, got {degree}.")
        self.degree = degree
        self.ridge = ridge
        self.lasso = lasso
        self.feature_set = "v1"   # which src.features definition the training features came from
        self.feature_mean = None
        self.feature_std = None
        self.coeffs_x = None
        self.coeffs_y = None
        self.gain_x = np.array([1.0, 0.0])   # (slope, intercept)
        self.gain_y = np.array([1.0, 0.0])

    @property
    def is_fitted(self) -> bool:
        return self.coeffs_x is not None

    # --- Design matrices ---------------------------------------------------

    def _design_matrix(self, scaled_features, idxs):
        """Columns: intercept + every monomial of the selected features up to `degree`."""
        sub = scaled_features[:, list(idxs)]
        columns = [np.ones(sub.shape[0])]
        for d in range(1, self.degree + 1):
            for combo in combinations_with_replacement(range(sub.shape[1]), d):
                columns.append(np.prod(sub[:, combo], axis=1))
        return np.column_stack(columns)

    def _scale(self, features):
        return (features - self.feature_mean) / self.feature_std

    def _ridge_solve(self, design, target):
        if self.lasso > 0.0:
            from sklearn.linear_model import Lasso   # imported here: only needed when the L1 penalty is used
            solver = Lasso(alpha=self.lasso, fit_intercept=True, max_iter=100000, tol=1e-6, precompute=True)
            solver.fit(design[:, 1:], target)         # column 0 is the intercept: handled by fit_intercept
            return np.concatenate([[solver.intercept_], solver.coef_])
        if self.ridge <= 0.0:
            weights, *_ = np.linalg.lstsq(design, target, rcond=None)
            return weights
        reg = self.ridge * np.eye(design.shape[1])
        reg[0, 0] = 0.0
        return np.linalg.solve(design.T @ design + reg, design.T @ target)

    # --- Fit / predict -----------------------------------------------------

    def fit(self, features, targets):
        """Fit on (N, 7) features and (N, 2) screen-pixel targets."""
        feats = np.asarray(features, dtype=np.float64)
        targs = np.asarray(targets, dtype=np.float64)

        if feats.shape[0] < 3:
            raise ValueError(f"Need >= 3 calibration points, got {feats.shape[0]}.")
        if feats.shape[1] != len(self.FEATURE_NAMES):
            raise ValueError(f"Expected 7-dim features, got {feats.shape[1]}-dim.")

        self.feature_mean = feats.mean(axis=0)
        self.feature_std = feats.std(axis=0)
        self.feature_std[self.feature_std == 0] = 1.0
        scaled = self._scale(feats)

        design_x = self._design_matrix(scaled, self.X_FEATURE_IDXS)
        design_y = self._design_matrix(scaled, self.Y_FEATURE_IDXS)
        self.coeffs_x = self._ridge_solve(design_x, targs[:, 0])
        self.coeffs_y = self._ridge_solve(design_y, targs[:, 1])

        # Gain correction: screen ~ slope * raw_pred + intercept
        self.gain_x = np.polyfit(design_x @ self.coeffs_x, targs[:, 0], 1)
        self.gain_y = np.polyfit(design_y @ self.coeffs_y, targs[:, 1], 1)
        return self

    def predict(self, features):
        """Map features to screen px. (7,) -> (2,) ; (N, 7) -> (N, 2)."""
        if not self.is_fitted:
            raise RuntimeError("OLS model is not fitted.")
        feats = np.asarray(features, dtype=np.float64)
        single = feats.ndim == 1
        scaled = self._scale(np.atleast_2d(feats))

        raw_x = self._design_matrix(scaled, self.X_FEATURE_IDXS) @ self.coeffs_x
        raw_y = self._design_matrix(scaled, self.Y_FEATURE_IDXS) @ self.coeffs_y
        out = np.column_stack([
            self.gain_x[0] * raw_x + self.gain_x[1],
            self.gain_y[0] * raw_y + self.gain_y[1],
        ])
        return out[0] if single else out

    def residuals(self, features, targets):
        """Per-point absolute (x, y) and 2D Euclidean residuals in px."""
        diff = self.predict(features) - np.asarray(targets, dtype=np.float64)
        return np.abs(diff[:, 0]), np.abs(diff[:, 1]), np.hypot(diff[:, 0], diff[:, 1])

    # --- Persistence -------------------------------------------------------

    def save(self, path):
        np.savez(
            path,
            degree=self.degree, ridge=self.ridge, lasso=self.lasso, feature_set=self.feature_set,
            feature_mean=self.feature_mean, feature_std=self.feature_std,
            coeffs_x=self.coeffs_x, coeffs_y=self.coeffs_y,
            gain_x=self.gain_x, gain_y=self.gain_y,
        )

    @classmethod
    def load(cls, path):
        data = np.load(path)
        if "feature_mean" not in data.files:
            raise KeyError(
                f"{path} was saved by an older model format. "
                "Re-run `python -m src.calibration`."
            )
        model = cls(degree=int(data["degree"]), ridge=float(data["ridge"]),
                    lasso=float(data["lasso"]) if "lasso" in data.files else 0.0)
        model.feature_set = str(data["feature_set"]) if "feature_set" in data.files else "v1"
        model.feature_mean = data["feature_mean"]
        model.feature_std = data["feature_std"]
        model.coeffs_x = data["coeffs_x"]
        model.coeffs_y = data["coeffs_y"]
        model.gain_x = data["gain_x"]
        model.gain_y = data["gain_y"]
        return model

    # --- Diagnostics -------------------------------------------------------

    @classmethod
    def print_feature_diagnostics(cls, features, targets):
        """Print per-feature std and correlation with the screen targets.

        Useful to spot near-constant columns (a sign of head-still calibration).
        """
        feats = np.asarray(features, dtype=np.float64)
        targs = np.asarray(targets, dtype=np.float64)
        print("\n-- Feature diagnostics -----------------------------")
        print(f"{'feature':>8}  {'std':>8}  {'corr->X':>8}  {'corr->Y':>8}")
        for i, name in enumerate(cls.FEATURE_NAMES):
            col = feats[:, i]
            std = float(np.std(col))
            cx = float(np.corrcoef(col, targs[:, 0])[0, 1]) if std > 1e-9 else float("nan")
            cy = float(np.corrcoef(col, targs[:, 1])[0, 1]) if std > 1e-9 else float("nan")
            flag = "  <- LOW VARIANCE" if std < 1e-4 else ""
            print(f"{name:>8}  {std:>8.5f}  {cx:>+8.3f}  {cy:>+8.3f}{flag}")
        print("----------------------------------------------------\n")
