"""Single-hidden-layer gaze network, one instance per screen axis.

    inputs -> Linear (learnable bias) -> ReLU -> Linear -> coordinate

`MLPRegressor` trains one such network for X and one for Y and exposes the same
interface as `regression.OLS` (fit / predict / residuals / save / load), so
`Calibration` can use either.
"""

import os

import numpy as np
import torch


class MLP(torch.nn.Module):
    """inputs (B, n_inputs) -> hidden ReLU layer (learnable bias) -> (B,) coordinate."""

    def __init__(self, n_inputs: int, n_hidden: int = 16, lr: float = 0.01, weight_decay: float = 0.0):
        super().__init__()
        self.hidden_layer = torch.nn.Linear(n_inputs, n_hidden)   # weights + learnable bias
        self.relu = torch.nn.ReLU()
        self.output_layer = torch.nn.Linear(n_hidden, 1)
        # AdamW with weight_decay=0 is plain Adam, so 0.0 means "weight decay off".
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

    def forward(self, x):
        return self.output_layer(self.relu(self.hidden_layer(x))).squeeze(-1)

    def inference(self, x) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            x_tensor = torch.as_tensor(np.atleast_2d(x), dtype=torch.float32)
            return self.forward(x_tensor).numpy()

    def train_full_batch(self, inputs, labels, val_inputs, val_labels,
                         n_epochs=2000, patience=100, on_epoch=None, report_every=100):
        """Full-batch training with early stopping on the validation loss.

        Stops after `n_epochs`, or earlier when the validation loss has not
        improved for `patience` epochs; the best weights are restored. When
        given, `on_epoch(epoch)` is called every `report_every` epochs.
        Returns {"train": [...], "val": [...]}: the MSE per epoch run.
        """
        criterion = torch.nn.MSELoss()
        best_loss, best_state, epochs_without_gain = float("inf"), None, 0
        history = {"train": [], "val": []}
        for epoch in range(1, n_epochs + 1):
            self.train()
            self.optimizer.zero_grad()
            train_loss = criterion(self.forward(inputs), labels)
            train_loss.backward()
            self.optimizer.step()

            self.eval()
            with torch.no_grad():
                val_loss = criterion(self.forward(val_inputs), val_labels).item()
            history["train"].append(train_loss.item())
            history["val"].append(val_loss)
            if val_loss < best_loss - 1e-6:
                best_loss, epochs_without_gain = val_loss, 0
                best_state = {k: v.clone() for k, v in self.state_dict().items()}
            else:
                epochs_without_gain += 1
                if epochs_without_gain >= patience:
                    break

            if on_epoch is not None and epoch % report_every == 0:
                on_epoch(epoch)

        if best_state is not None:
            self.load_state_dict(best_state)
        return history

    def train_model(self, train_loader, criterion=None, n_epochs=100):
        criterion = criterion or torch.nn.MSELoss()
        self.train()
        for _ in range(n_epochs):
            for features, targets in train_loader:
                self.optimizer.zero_grad()
                loss = criterion(self.forward(features), targets)
                loss.backward()
                self.optimizer.step()


class MLPRegressor:
    """Per-axis MLPs on the 7D gaze feature vector (lx, ly, rx, ry, yaw, pitch, roll).

    The two eyes are averaged, then each axis gets its own input vector:

        X network  <-  [mean(lx, rx), yaw, pitch, roll]
        Y network  <-  [mean(ly, ry), yaw, pitch, roll]

    Inputs and pixel targets are standardised with the mean/std of the
    calibration (training) data; the same statistics are stored and re-applied
    at prediction time.
    """

    N_INPUTS = 4

    def __init__(self, n_hidden: int = 16, n_epochs: int = 2000, lr: float = 0.01,
                 patience: int = 100, n_val_points: int = 5, val_fraction: float = 0.15,
                 weight_decay: float = 0.0):
        self.weight_decay = weight_decay  # 0.0 = off; typical values 1e-3 .. 1e-1
        self.n_hidden = n_hidden
        self.n_epochs = n_epochs          # maximum; early stopping may end sooner
        self.lr = lr
        self.patience = patience
        self.n_val_points = n_val_points  # whole calibration points held out for early stopping
        self.val_fraction = val_fraction  # fallback random-frame split when no groups are given
        self.network_x = MLP(self.N_INPUTS, n_hidden, lr, weight_decay)
        self.network_y = MLP(self.N_INPUTS, n_hidden, lr, weight_decay)
        self.input_mean = None   # (2, N_INPUTS): row 0 = X inputs, row 1 = Y inputs
        self.input_std = None
        self.target_mean = None  # (2,)
        self.target_std = None
        self.train_idxs = self.val_idxs = None   # row split used by the last fit
        self.history = [None, None]              # per-axis {"train": [...], "val": [...]} MSE per epoch

    @property
    def is_fitted(self) -> bool:
        return self.input_mean is not None

    # --- Inputs ------------------------------------------------------------

    @staticmethod
    def _axis_inputs(features):
        """(N, 7) -> (2, N, N_INPUTS): per-axis vectors with the eyes averaged."""
        feats = np.atleast_2d(np.asarray(features, dtype=np.float64))
        eye_x = (feats[:, 0] + feats[:, 2]) / 2.0
        eye_y = (feats[:, 1] + feats[:, 3]) / 2.0
        head_pose = feats[:, 4:7]
        return np.stack([np.column_stack([eye_x, head_pose]),
                         np.column_stack([eye_y, head_pose])])

    @staticmethod
    def _safe_std(arr, axis=0):
        std = arr.std(axis=axis)
        std[std == 0] = 1.0
        return std

    def _scale_inputs(self, axis_inputs):
        return (axis_inputs - self.input_mean[:, None, :]) / self.input_std[:, None, :]

    # --- Fit / predict -----------------------------------------------------

    def fit(self, features, targets, progress=None, groups=None):
        """Fit on (N, 7) features and (N, 2) screen-pixel targets (full batch).

        Early stopping needs a validation set. With `groups` (N,), the
        calibration-point index of every row, `n_val_points` whole points are
        held out: all their frames go to validation and none to training, so
        the validation loss measures error at screen positions the network
        never saw. Without `groups` (or with too few points) a random
        `val_fraction` of the rows is used instead; frames of one point are
        near-duplicates, so that mostly detects a loss plateau.
        `progress(fraction)` is called roughly every 100 epochs with the
        overall completion in [0, 1].
        """
        axis_inputs = self._axis_inputs(features)
        targs = np.asarray(targets, dtype=np.float64)

        self.input_mean = axis_inputs.mean(axis=1)
        self.input_std = self._safe_std(axis_inputs, axis=1)
        self.target_mean = targs.mean(axis=0)
        self.target_std = self._safe_std(targs)

        scaled_inputs = self._scale_inputs(axis_inputs)
        scaled_targets = (targs - self.target_mean) / self.target_std

        self.network_x = MLP(self.N_INPUTS, self.n_hidden, self.lr, self.weight_decay)   # fresh weights
        self.network_y = MLP(self.N_INPUTS, self.n_hidden, self.lr, self.weight_decay)

        n_rows = len(scaled_targets)
        rng = np.random.default_rng(0)
        unique_groups = None if groups is None else np.unique(groups)
        if unique_groups is not None and len(unique_groups) >= self.n_val_points + 3:
            held_out = rng.choice(unique_groups, self.n_val_points, replace=False)
            val_mask = np.isin(groups, held_out)
            train_idxs, val_idxs = np.flatnonzero(~val_mask), np.flatnonzero(val_mask)
        else:
            order = rng.permutation(n_rows)
            n_val = int(round(n_rows * self.val_fraction))
            if n_val < 1 or n_rows - n_val < 2:       # too few rows to hold any out
                train_idxs = val_idxs = order
            else:
                train_idxs, val_idxs = order[n_val:], order[:n_val]
        self.train_idxs, self.val_idxs = train_idxs, val_idxs   # kept for diagnostics
        self.history = [None, None]                              # per-axis loss curves (MSE, standardised units)

        for axis, network in enumerate((self.network_x, self.network_y)):
            def to_tensor(arr):
                return torch.tensor(arr, dtype=torch.float32)

            def on_epoch(epoch, axis=axis):
                if progress is not None:
                    progress((axis + epoch / self.n_epochs) / 2.0)

            self.history[axis] = network.train_full_batch(
                to_tensor(scaled_inputs[axis][train_idxs]), to_tensor(scaled_targets[train_idxs, axis]),
                to_tensor(scaled_inputs[axis][val_idxs]), to_tensor(scaled_targets[val_idxs, axis]),
                n_epochs=self.n_epochs, patience=self.patience, on_epoch=on_epoch,
            )
            if progress is not None:
                progress((axis + 1) / 2.0)
        return self

    def predict(self, features):
        """Map features to screen px. (7,) -> (2,) ; (N, 7) -> (N, 2)."""
        if not self.is_fitted:
            raise RuntimeError("MLPRegressor is not fitted.")
        single = np.asarray(features).ndim == 1
        scaled_inputs = self._scale_inputs(self._axis_inputs(features))

        out = np.column_stack([self.network_x.inference(scaled_inputs[0]),
                               self.network_y.inference(scaled_inputs[1])])
        pos = out * self.target_std + self.target_mean
        return pos[0] if single else pos

    def residuals(self, features, targets):
        """Per-point absolute (x, y) and 2D Euclidean residuals in px."""
        diff = self.predict(features) - np.asarray(targets, dtype=np.float64)
        return np.abs(diff[:, 0]), np.abs(diff[:, 1]), np.hypot(diff[:, 0], diff[:, 1])

    # --- Persistence -------------------------------------------------------

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "n_hidden": self.n_hidden,
            "state_dict_x": self.network_x.state_dict(),
            "state_dict_y": self.network_y.state_dict(),
            "input_mean": torch.tensor(self.input_mean),
            "input_std": torch.tensor(self.input_std),
            "target_mean": torch.tensor(self.target_mean),
            "target_std": torch.tensor(self.target_std),
        }, path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, weights_only=True)
        if "state_dict_x" not in data:
            raise KeyError(
                f"{path} was saved by an older MLP format. "
                "Re-run `python -m src.calibration --model mlp`."
            )
        model = cls(n_hidden=int(data["n_hidden"]))
        model.network_x.load_state_dict(data["state_dict_x"])
        model.network_y.load_state_dict(data["state_dict_y"])
        model.input_mean = data["input_mean"].numpy()
        model.input_std = data["input_std"].numpy()
        model.target_mean = data["target_mean"].numpy()
        model.target_std = data["target_std"].numpy()
        return model
