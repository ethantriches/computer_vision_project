# Project diary

## 2026-11-08

Session summary: MLP gaze model, split of the pipeline into data gathering /
training / inference, evaluation by cross-validation, and a first look at the
data. Everything below was tested on synthetic data unless a result from the
real recordings is quoted explicitly.

### 1. Pipeline structure

The old `src/calibration.py` did collection, fitting and tracking in one class.
It is now split in three:

| File | Role | Run with |
|---|---|---|
| `src/data_gathering.py` | records raw frames at known screen points | `python -m src.data_gathering` |
| `src/training.py` | cross-validation, R^2, loss graph, trains and saves OLS + MLP | `python -m src.training` |
| `src/gaze_pipeline.py` | inference: frame -> features -> model -> filtered (x, y) | used by `main.py`, `src/game.py` |

`src/calibration.py` was deleted. `main.py` and `src/game.py` now use
`GazePipeline` (attribute `self.pipeline`). README paths were updated.

### 2. Data gathering (`src/data_gathering.py`)

- Asks for a name in CAPS before starting.
  - `ETHAN` -> `data/raw_data/ETHAN/ETHAN_<n+1>.npz` (n = highest existing index),
    or `ETHAN_0` if there is no file yet.
  - `ETHAN_n` -> that exact file. If it exists: "The name is already taken.
    Proceed either way? y/n". `y` overwrites, `n` goes back to the name prompt.
  - Invalid names (anything but letters/digits plus optional `_<number>`) are rejected.
- 5x5 grid of points in random order. Per point: 25 settle frames (discarded),
  then 70 frames stored. Frames are filtered by a One Euro Filter before storing.
- Saves every frame (not averages): `samples` (N, 7), `point_idxs`,
  `target_fractions`, `screen_size`.
- Idle screen (fullscreen): title, output path, key list (`s` start, `q` quit,
  close window = quit) and live face status. It disappears when gathering starts.
  One session = one file; after saving only `q` works.

### 3. The models

Features (7D): `lx, ly, rx, ry, yaw, pitch, roll`.

**OLS** (`src/regression.py`, unchanged): X from `lx, rx, yaw`; Y from `ry, pitch`;
inputs standardised with training mean/std; polynomial degree set by
`OLS_DEGREE` in `training.py` (currently 1); ridge penalty; per-axis gain.
Fitted on the per-point trimmed means (one row per file and point).

**MLP** (`src/NeuralNetwork.py`, rewritten several times):
1. First design: two eye branches, Gaussian output (mean/std for x and y).
2. Final design (what exists now): one small network per axis.
   - X input: `[mean(lx, rx), yaw, pitch, roll]`; Y input: `[mean(ly, ry), yaw, pitch, roll]`.
   - `Linear(4 -> 16)` with learnable bias -> ReLU -> `Linear(16 -> 1)`.
   - MSE loss; no std output any more.
   - Inputs and pixel targets are standardised with the training mean/std; the
     same statistics are stored in the model file and re-applied at prediction.
     `MLP` outputs standardised values, `MLPRegressor.predict` converts back to px.
   - Trained on every recorded frame (about 1750 per session), full batch.
3. `MLPRegressor` has the same interface as `OLS` (`fit/predict/residuals/save/load`).

### 4. Training details

- **Speed:** the first version looped over a `DataLoader` and took ~90 s per fit
  (it looked like a crash because the window froze). Replaced by direct
  full-batch tensor training (`train_full_batch`): ~13 s.
- **Early stopping:** max 2000 epochs, patience 100, best weights restored.
  - First: validation = random 15% of the frames. This turned out to be useless,
    because frames of one point are near-duplicates (the loss curves looked
    healthy while the CV was bad).
  - Now: **5 whole calibration points are held out** (`n_val_points=5`) via the
    new `groups` argument, so validation measures error at unseen positions.
    Falls back to the random split if no groups are given or there are fewer
    than 8 points.
- **Weight decay** (optional, off by default): `--weight-decay 0.01`, AdamW;
  0 = plain Adam. Same value in CV and final fit.

### 5. Evaluation (`src/training.py`)

- **Default data:** all of `data/raw_data` (all people, all sessions).
  `--name ETHAN` restricts to one person, `--name ETHAN_2` to one file.
  Warns if files were recorded on different screen sizes.
- **Cross-validation:** group k-fold (default 5) over calibration points, so held-out
  positions are unseen in every session. Out-of-fold predictions give R^2 (x, y),
  mean 2D error in px, fold std, MAE and RMSE per axis, for OLS and MLP.
- **Final fit:** both models trained on all data and saved to
  `data/calibration/model.npz` and `data/calibration/model_mlp.pt`.
- **Loss-per-epoch graph:** `data/training/loss_per_epoch_<NAME>.png`, per axis,
  RMSE in px on a log axis (plain px tick labels). MLP train/validation curves;
  OLS has no epochs (closed form), so it is drawn as dashed reference lines,
  fitted on the MLP's training points only so the comparison is fair.
- `python -m src.training --folds 5 --no-show --weight-decay 0.0` are the options.

### 6. Data shapes (`src/data_shapes.py`)

`python -m src.data_shapes` writes one image per parameter (`lx, ly, rx, ry, yaw,
pitch, roll`) to `images/data_shapes/`: parameter vs screen X and vs screen Y,
per-point means with within-point spread bars, correlation r in the legend,
colour = person, marker = session.

### 7. Findings on the real recordings (ANNA_0, ETHAN_0, ETHAN_1; screen 1493x933)

- **X is consistent:** `lx`, `rx` correlate with screen X at 0.77-0.97 in all sessions.
- **Y is weak:** `ly`, `ry` have signal-to-noise about 1 (between-point std about
  equal to within-point jitter), correlation with Y only 0.05-0.45 and the
  sign changes between sessions.
- **People differ:** ETHAN turns the head (yaw varies 6.4x more between points than
  within), ANNA mostly moves the eyes (1.5x). Mean pitch is about 0.13 for ETHAN
  and about 0 for ANNA. Pooling people therefore hurts; one person's data fits better.
- **Loss curves are misleading** (random-frame validation): they suggested the MLP
  beat OLS (X ~50 vs ~95 px, Y ~160 vs ~250 px), but CV on held-out points said otherwise.
- **Cross-validation on ETHAN (2 files)**

  | Model / early stopping | R^2 x | R^2 y | mean 2D px |
  |---|---|---|---|
  | OLS | 0.943 | 0.009 | 254.5 |
  | MLP, random-frame validation | 0.867 | -1.057 | 354.3 |
  | MLP, 5 held-out points | 0.892 | -0.074 | 279.0 |

  Y has essentially no transferable signal for either model (R^2 about 0; RMSE
  about equal to the spread of the Y targets). Held-out-point early stopping removed
  most of the MLP's overfitting, and the user reports a visible improvement
  around the centre of the screen. The MLP approaches OLS but does not beat it.

### 8. UI

- `data_gathering.py`: idle controls screen (see section 2).
- `main.py`: controls panel over the webcam preview showing the model, the keys
  (`d s r c n f q`), the ON/off state of the toggles and the face status. Hidden
  while the calibration or fixation test windows are open.

### 9. Open items / next steps

1. **Better vertical features** (the main bottleneck): vertical iris offset
   normalised by eyelid opening, MediaPipe blendshapes (`eyeLookUp/Down`);
   success metric = CV R^2 for Y clearly above 0 and consistent across sessions.
2. **Leave-one-session-out evaluation** in `training.py` (a new session is the
   real use case; the current CV only holds out points).
3. **Weight-decay sweep** (0, 0.01, 0.1) and smaller hidden layer (4-8 units);
   possibly input-noise augmentation.
4. **Per-person models** as the default workflow instead of pooling.
5. Optional: per-person mean subtraction in `data_shapes` to see whether slopes agree.
6. Cleanups noted but not done: README is outdated (describes the 9-point 1-D
   linear tool), `diagnostic.py` still reads the old calibration files,
   `data/calibration/calibration_features.npy` and the old model files are obsolete.
