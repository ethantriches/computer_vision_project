# Webcam gaze tracker

A gaze tracker that estimates where a user is looking on the screen (horizontal and vertical) using only the integrated webcam of a Lenovo Yoga laptop. It runs on the CPU, without a GPU.

> **This project is not yet working.** It still needs time, and compatibility with other setups (cameras, laptops, screens) is not yet a sure thing.

**Status: work in progress.** The current focus is how the data is gathered and processed, not which model is used.

## Main finding

**This is not mainly a model problem. It is a data processing and data gathering problem.**

A plain linear model (ordinary least squares, OLS) was compared with a neural network (MLP) and with polynomial regression:

* **MLP:** it did not beat the linear model on average in the main comparisons.
* **Polynomial regression (degree 2 to 5):** it did worse than the linear model when calibrating and testing on a single session, which is how the tool is used. Degree 2 or 3 helped only in some other settings (see [Results](#results)).
* **Data processing:** changing how one feature is measured cut the error of the linear model by more than half. No model change came close to that.

The mapping from iris position to screen position is close to linear, so a linear model is enough. What limits accuracy is the quality of the signal and how stable it is from one recording session to the next.

## How it works

1. **Capture.** The webcam is opened at 1280x720 and each frame is mirrored.
2. **Landmarks.** MediaPipe Face Landmarker finds 478 face points and the head pose.
3. **Features.** Seven numbers are computed per frame: the horizontal and vertical offset of each iris (`lx, ly, rx, ry`) and the head angles (`yaw, pitch, roll`). The iris offset is measured from the midpoint of the two eye corners and divided by the distance between the eyes.
4. **Filtering.** A One Euro Filter reduces jitter.
5. **Model.** A linear model maps the features to screen pixels. X uses `lx, rx, yaw`. Y uses `ry, pitch`.
6. **Output filtering.** A second One Euro Filter smooths the point shown on screen.

### What drives the model

The Pearson correlations below show which inputs carry the information. `lx` and `rx` follow the horizontal screen position, `ly` and `ry` follow the vertical one. The head angles are only weakly related to where the user looks.

<p align="center">
  <img src="example_images/pearson_matrix_ETHAN_v2.png" alt="Heat map of Pearson correlations between the seven features and the screen coordinates" width="650"/>
</p>

*8750 frames from 5 sessions of one person.*

## Data

### What the program records

The user looks at dots on a 5x5 grid, shown in random order. For each dot, the first 25 frames are discarded and the next 70 are kept. Each recording is one `.npz` file in `data/raw_data/<NAME>/` and contains:

| Field | Content |
| --- | --- |
| `samples` | the 7 filtered features of every frame |
| `point_idxs`, `target_fractions` | which dot each frame belongs to, and where the dots are |
| `screen_size`, `frame_size` | screen and camera resolution |
| `raw_landmarks` | all 478 face points, unfiltered |
| `blendshapes` | 52 MediaPipe expression scores |
| `transforms` | 4x4 head pose matrix |
| `timestamps` | time of each frame |

Saving the raw landmarks means new features can be tested on old recordings without recording again. Recordings made with an earlier version of the program only contain the features, not the raw fields.

The recordings describe real faces. Treat them as personal data.

### Faces in the data

The data contains **two faces: the author and the author's girlfriend**. All results below come from the author's recordings only (5 sessions). The second face has a single session in the old format and has not been used to measure generalisation.

## Results

All errors are the mean distance in pixels between the predicted point and the dot, on a 1493x933 screen. Lower is better.

### The largest improvement came from the features

The vertical iris offset was first measured from the midpoint of the eyelids. The eyelids move with the eye, so this removed most of the vertical signal. Measuring from the eye corners, which do not move with the gaze, fixed it.

| Linear model | Eyelid reference | Eye corner reference |
| --- | --- | --- |
| Mean 2D error | 258 px | 116 px |
| R2 of the vertical position | -1.21 | 0.61 |

*One recording session (plus a short vertical-only one used for training), averaged over 5 splits.*

### Linear model against polynomial regression

| Test setting | degree 1 | degree 2 | degree 3 | degree 4 | degree 5 |
| --- | --- | --- | --- | --- | --- |
| Calibrate and test in the same session, new screen positions | **125** | 136 | 157 | 245 | 476 |
| Test on a session never seen in training | 173 | **167** | 183 | 1123 | 551 |
| 5 sessions pooled, new screen positions | 148 | 139 | **131** | 140 | 160 |

On a new session, the 6 px advantage of degree 2 is within the noise. Degree 3 has an advantage only when many sessions are pooled. High degrees break down when the head pose leaves the range seen in training.

### Linear model against MLP

**MLP architecture:** one network for X and one for Y. Each is `Linear(4, 16) -> ReLU -> Linear(16, 1)`, applied to each eye with shared weights (inputs: one iris offset, yaw, pitch, roll), with the two outputs averaged. It is trained with mean squared error and AdamW, with early stopping on 5 screen positions held out from training.

| Test setting | Linear (OLS) | MLP |
| --- | --- | --- |
| Calibrate and test in one session, new screen positions | **117** | 147 |
| Train on 4 sessions, test on a 5th | **176** | 210 |

With more training sessions the MLP closed much of the gap, but it did not overtake the linear model in the range tested (up to 4 training sessions). Variants with fewer head pose inputs, and with a direct linear connection, narrowed the gap further without establishing an advantage.

### Cross-validation heat maps: degree and regularisation

Each cell is the cross-validation error for one polynomial degree and one ridge (L2) penalty. Lighter is better.

**Test on a new session:**

<p align="center">
  <img src="example_images/heatmap_ridge_degree_session_cv_ETHAN.png" alt="Heat map of error by polynomial degree and ridge penalty, testing on a new session" width="650"/>
</p>

**Test on new screen positions, sessions pooled:**

<p align="center">
  <img src="example_images/heatmap_ridge_degree_position_cv_ETHAN.png" alt="Heat map of error by polynomial degree and ridge penalty, testing on new screen positions" width="650"/>
</p>

Regularisation does not change the picture. The best cell for a new session (degree 1 with a very large penalty) is not reliably better than the default. The same analysis with a lasso (L1) penalty gives the same conclusions ([new session](example_images/heatmap_lasso_degree_session_cv_ETHAN.png), [new screen positions](example_images/heatmap_lasso_degree_position_cv_ETHAN.png)). There is also a plot of the [error against degree alone](example_images/poly_degree_cv_ETHAN.png).

## How to run

Tested on Windows 11.

```bash
git clone https://github.com/ethantriches/computer_vision_project
cd computer_vision_project
pip install opencv-python mediapipe numpy scipy torch matplotlib seaborn pandas scikit-learn
```

The MediaPipe model (`face_landmarker.task`) is downloaded on first launch. Run all commands from the project root.

```bash
# 1. Record a session. Type your name in capitals, then press 's' and follow the dot.
python -m src.data_gathering

# 2. Train and save the models.
python -m src.training --name YOURNAME --features v2

# 3. Track your gaze.
python main.py --model ols
```

`--features v2` selects the eye corner reference. Without it, training uses the older eyelid reference, which is much worse vertically.

### Keys in `main.py`

| Key | Action |
| --- | --- |
| `d` | toggle the debug overlay on the webcam preview |
| `s` | save a gaze trace to file |
| `r` | reset logs and filters |
| `c` | start or finish the calibration test |
| `n` | next test dot |
| `f` | start or finish the fixation test |
| `q` | quit |

## What each file does

### Running the tracker

| File | Description |
| --- | --- |
| `main.py` | live tracking, with the calibration and fixation tests |
| `src/game.py` | ball popping game controlled by gaze (`python -m src.game`) |
| `src/gaze_pipeline.py` | turns a webcam frame into a screen position using a trained model |

### Data and features

| File | Description |
| --- | --- |
| `src/data_gathering.py` | records sessions (`--only-y` shows a vertical column of dots) |
| `src/landmarks.py` | wrapper around MediaPipe Face Landmarker |
| `src/features.py` | feature definitions computed from raw landmarks (`v1` eyelid, `v2` eye corner, `v3` eye corner with head roll correction) |
| `src/gaze.py` | original feature extraction and debug drawing |
| `src/filters.py`, `src/OneEuroFilter.py` | jitter filtering |

### Models and training

| File | Description |
| --- | --- |
| `src/regression.py` | linear and polynomial least squares, with ridge or lasso penalty |
| `src/NeuralNetwork.py` | the MLP |
| `src/training.py` | cross-validation, final fit and loss curves |

### Analysis

| File | Description |
| --- | --- |
| `src/model_eval.py` | linear model against MLP over several data splits and random seeds |
| `src/session_eval.py` | trains on some sessions and tests on another |
| `src/compare_runs.py` | compares two evaluation result files |
| `src/ols_check.py` | overfitting check of the linear model |
| `src/poly_cv.py` | error against polynomial degree |
| `src/hyperparam_tune.py` | degree and penalty heat maps |
| `src/correlations.py` | Pearson correlation tables |
| `src/data_shapes.py` | plots of each feature against screen position |

### Utilities

| File | Description |
| --- | --- |
| `src/utility.py` | camera setup, screen resolution and small helpers |
| `src/plots.py` | error and scatter plots |
| `src/statistics.py` | error summaries |
| `diagnostic.py` | script from an earlier version that no longer runs |

## Limitations

* The results come from one person, one laptop and a small number of sessions.
* A new session gives a clearly larger error than the session used for calibration (about 173 px against 125 px), mainly because head posture changes.
* Head movement is not fully compensated.
* The accuracy is far from that of dedicated eye tracking hardware.

## Future work

The aim is to get as much performance as possible from the hardware at hand (the integrated webcam of a Lenovo Yoga laptop) by improving how data is gathered and processed.

**Data gathering**

* Record more sessions, under varied lighting and postures.
* Make each session more consistent, for example with a short correction step at the start.

**Data processing**

* Better compensation of head pose using the 4x4 head matrix that is already recorded.
* Better eye features, especially for the vertical direction.
* Features that stay stable from one session to the next.

**Generalisation to other faces (not tested)**

To adapt the tracker to a different face, a second model would be trained on the facial landmarks of the new person. It would take the output of the main model (the linear OLS) as its input and translate it into a screen position better suited to the characteristics of that face. This is only a proposal: no test has been conducted.

## License

MIT. The One Euro Filter in `src/OneEuroFilter.py` has its own license, in `src/LICENSE.txt`.
