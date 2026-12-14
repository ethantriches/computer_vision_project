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
    """inputs (B, n_inputs) -> hidden ReLU layer (learnable bias) -> (B,) coordinate.

    Inputs of shape (B, 2, n_inputs) hold one vector per eye: the SAME network (shared weights) is
    applied to each eye and the two outputs are averaged (fusion at the output).

    With `linear_skip` the output is a direct linear function of the inputs PLUS the usual
    hidden-layer path: coordinate = Linear(x) + Linear(ReLU(Linear(x))). The linear part carries the
    overall trend (as OLS does) and keeps extrapolating it where few training points exist, the
    hidden layer only learns the nonlinear correction.
    """

    def __init__(self, n_inputs: int, n_hidden: int = 16, lr: float = 0.01, weight_decay: float = 0.0,
                 linear_skip: bool = False):
        super().__init__()
        self.hidden_layer = torch.nn.Linear(n_inputs, n_hidden)   # weights + learnable bias
        self.relu = torch.nn.ReLU()
        self.output_layer = torch.nn.Linear(n_hidden, 1)
        self.skip_layer = torch.nn.Linear(n_inputs, 1) if linear_skip else None   # direct input -> output path
        # AdamW with weight_decay=0 is plain Adam, so 0.0 means "weight decay off".
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

    def forward(self, x):
        out = self.output_layer(self.relu(self.hidden_layer(x))).squeeze(-1)
        if self.skip_layer is not None:
            out = out + self.skip_layer(x).squeeze(-1)
        return out.mean(dim=1) if out.dim() == 2 else out   # (B, 2 eyes) -> (B,)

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

    Each axis has its own network. How the two eyes are combined depends on `fusion`:

        "input"  (default)  the eyes are averaged BEFORE the network:
                            X network <- [mean(lx, rx), yaw, pitch, roll]
                            Y network <- [mean(ly, ry), yaw, pitch, roll]
        "output"            each eye goes through the SAME network (shared weights) with the head pose,
                            and the two predictions are averaged AFTER it:
                            X: mean( net([lx, yaw, pitch, roll]), net([rx, yaw, pitch, roll]) )
                            Y: mean( net([ly, yaw, pitch, roll]), net([ry, yaw, pitch, roll]) )
                            (same number of parameters as "input")

    The head-pose columns (0 yaw, 1 pitch, 2 roll) each axis network receives are chosen with
    `pose_x` / `pose_y` (default: all three). Fewer pose inputs mean fewer ways to overfit when only a
    few distinct screen positions were recorded.

    Inputs and pixel targets are standardised with the mean/std of the
    calibration (training) data; the same statistics are stored and re-applied
    at prediction time.
    """

    POSE_CHOICES = {"all": (0, 1, 2), "yaw": (0,), "pitch": (1,), "none": ()}   # named head-pose subsets (CLI)

    def __init__(self, n_hidden: int = 16, n_epochs: int = 2000, lr: float = 0.01,
                 patience: int = 100, n_val_points: int = 5, val_fraction: float = 0.15,
                 weight_decay: float = 0.0, seed: int = 0, fusion: str = "input",
                 pose_x=(0, 1, 2), pose_y=(0, 1, 2), linear_skip: bool = False):
        if fusion not in ("input", "output"):
            raise ValueError(f"fusion must be 'input' or 'output', got {fusion!r}.")
        self.fusion = fusion
        self.linear_skip = linear_skip    # add a direct linear input -> output path to each network
        self.pose_idxs = (tuple(pose_x), tuple(pose_y))             # head-pose columns per axis network
        self.n_inputs = tuple(1 + len(p) for p in self.pose_idxs)   # eye value + head-pose columns
        self.seed = seed                  # fixes the weight initialisation of every fit
        self.feature_set = "v1"           # which src.features definition the training features came from
        self.weight_decay = weight_decay  # 0.0 = off; typical values 1e-3 .. 1e-1
        self.n_hidden = n_hidden
        self.n_epochs = n_epochs          # maximum; early stopping may end sooner
        self.lr = lr
        self.patience = patience
        self.n_val_points = n_val_points  # whole calibration points held out for early stopping
        self.val_fraction = val_fraction  # fallback random-frame split when no groups are given
        self.network_x = MLP(self.n_inputs[0], n_hidden, lr, weight_decay, linear_skip)
        self.network_y = MLP(self.n_inputs[1], n_hidden, lr, weight_decay, linear_skip)
        self.input_mean = None   # [X-network mean, Y-network mean], each (n_inputs of that axis,)
        self.input_std = None
        self.target_mean = None  # (2,)
        self.target_std = None
        self.train_idxs = self.val_idxs = None   # row split used by the last fit
        self.history = [None, None]              # per-axis {"train": [...], "val": [...]} MSE per epoch

    @property
    def is_fitted(self) -> bool:
        return self.input_mean is not None

    # --- Inputs ------------------------------------------------------------

    def _axis_inputs(self, features):
        """(N, 7) -> [X inputs, Y inputs]. Each is (N, n_inputs) with the eyes averaged ("input" fusion),
        or (N, 2 eyes, n_inputs) with one vector per eye ("output" fusion)."""
        feats = np.atleast_2d(np.asarray(features, dtype=np.float64))
        pose = feats[:, 4:7]
        arrays = []
        for (left_col, right_col), pose_cols in zip(((0, 2), (1, 3)), self.pose_idxs):
            head = pose[:, list(pose_cols)]
            left, right = feats[:, left_col], feats[:, right_col]
            if self.fusion == "input":
                arrays.append(np.column_stack([(left + right) / 2.0, head]))
            else:
                arrays.append(np.stack([np.column_stack([left, head]), np.column_stack([right, head])], axis=1))
        return arrays

    @staticmethod
    def _safe_std(arr, axis=0):
        std = arr.std(axis=axis)
        std[std == 0] = 1.0
        return std

    def _input_stats(self, axis_inputs):
        """Per-axis mean/std of every input column (pooled over rows and, for "output", over both eyes)."""
        pooled = [tuple(range(arr.ndim - 1)) for arr in axis_inputs]
        means = [arr.mean(axis=axes) for arr, axes in zip(axis_inputs, pooled)]
        stds = [self._safe_std(arr, axis=axes) for arr, axes in zip(axis_inputs, pooled)]
        return means, stds

    def _scale_inputs(self, axis_inputs):
        return [(arr - mean) / std for arr, mean, std in zip(axis_inputs, self.input_mean, self.input_std)]

    # --- Fit / predict -----------------------------------------------------

    def fit(self, features, targets, progress=None, groups=None, val_pool=None):
        """Fit on (N, 7) features and (N, 2) screen-pixel targets (full batch).

        Early stopping needs a validation set. With `groups` (N,), the
        calibration-point index of every row, `n_val_points` whole points are
        held out: all their frames go to validation and none to training, so
        the validation loss measures error at screen positions the network
        never saw. `val_pool` restricts which points may be chosen for that
        (e.g. so that supplementary recordings are never used as validation and the
        choice is the same with and without them). Without `groups` (or with too few points) a random
        `val_fraction` of the rows is used instead; frames of one point are
        near-duplicates, so that mostly detects a loss plateau.
        `progress(fraction)` is called roughly every 100 epochs with the
        overall completion in [0, 1].
        """
        axis_inputs = self._axis_inputs(features)
        targs = np.asarray(targets, dtype=np.float64)

        self.input_mean, self.input_std = self._input_stats(axis_inputs)
        self.target_mean = targs.mean(axis=0)
        self.target_std = self._safe_std(targs)

        scaled_inputs = self._scale_inputs(axis_inputs)
        scaled_targets = (targs - self.target_mean) / self.target_std

        torch.manual_seed(self.seed)   # same seed -> same initial weights -> repeatable fit
        self.network_x = MLP(self.n_inputs[0], self.n_hidden, self.lr, self.weight_decay,
                             self.linear_skip)   # fresh weights
        self.network_y = MLP(self.n_inputs[1], self.n_hidden, self.lr, self.weight_decay, self.linear_skip)

        n_rows = len(scaled_targets)
        rng = np.random.default_rng(0)
        unique_groups = None if groups is None else np.unique(groups)
        pool = None if unique_groups is None else (
            unique_groups if val_pool is None else np.intersect1d(unique_groups, val_pool))
        if pool is not None and len(pool) >= self.n_val_points + 3:
            held_out = rng.choice(pool, self.n_val_points, replace=False)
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
            "feature_set": self.feature_set,
            "fusion": self.fusion,
            "linear_skip": self.linear_skip,
            "state_dict_x": self.network_x.state_dict(),
            "state_dict_y": self.network_y.state_dict(),
            "pose_idxs": [list(p) for p in self.pose_idxs],
            "input_mean": [torch.tensor(m) for m in self.input_mean],
            "input_std": [torch.tensor(s) for s in self.input_std],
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
        pose_x, pose_y = data.get("pose_idxs", [[0, 1, 2], [0, 1, 2]])   # older files: all head-pose inputs
        model = cls(n_hidden=int(data["n_hidden"]), fusion=str(data.get("fusion", "input")),
                    pose_x=pose_x, pose_y=pose_y, linear_skip=bool(data.get("linear_skip", False)))
        model.feature_set = str(data.get("feature_set", "v1"))
        model.network_x.load_state_dict(data["state_dict_x"])
        model.network_y.load_state_dict(data["state_dict_y"])
        # older files stored one (2, 4) array; newer ones a list with one vector per axis network
        model.input_mean = [row.numpy() for row in data["input_mean"]]
        model.input_std = [row.numpy() for row in data["input_std"]]
        model.target_mean = data["target_mean"].numpy()
        model.target_std = data["target_std"].numpy()
        return model
