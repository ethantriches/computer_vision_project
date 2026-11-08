# Webcam gaze tracker

A horizontal gaze estimator that maps a user's eye position to a coordinate on their screen, using a standard laptop webcam and a 9-point personal calibration. Runs at ~30 fps on a modern CPU with no GPU required.

<p align="center">
  <img src="plot_iris_horizontal_position.png" alt="Predicted gaze (red) clustering near the 5 test stimuli (blue) along a horizontal line" width="650"/>
</p>

*Predicted gaze positions (red) plotted against the 5 test stimuli (blue) after calibration. The tracker outputs only a horizontal coordinate; vertical is fixed to the screen center (see [Limitations](#limitations)).*

## What it does

1. Uses Google's MediaPipe Face Mesh to locate iris landmarks and eye corners in each webcam frame.
2. Extracts a 4-dimensional gaze feature: the horizontal and vertical offset of each iris from the center of its eye, normalized by the inter-ocular distance.
3. Runs a one-time 9-point calibration where the user fixates on a grid of dots. A linear least-squares regression fits a mapping from the 4D gaze feature to screen-x coordinates.
4. At runtime, applies that mapping every frame and displays a gaze cursor on a fullscreen canvas.

## Results

Measured on the author's setup (1492 × 932 px display, 50 cm viewing distance, fixed head position):

| Metric | Value |
| --- | --- |
| Mean horizontal error | 301 px (~20% of screen width) |
| Median horizontal error | 258 px (~17% of screen width) |
| Samples within 100 px of target | 18% |

The full test-session error plot is in [`plot_error.png`](plot_error.png).

These numbers are after a post-hoc fix described in the [Evaluation protocol](#evaluation-protocol) section that excludes saccade-transition frames from the error statistics.

## How to run

Tested on Python 3.11, Windows 10, and a built-in laptop webcam.

```bash
git clone <this repo>
cd computer_vision_project
pip install opencv-python mediapipe numpy matplotlib
```

On first launch, `face_landmarker.task` (the MediaPipe model) is downloaded automatically.

```bash
# 1. Calibrate — follow the blue dots with your eyes, keeping your head still
python -m src.data_gathering   # record data, then: python -m src.training
# Press 's' to start; the 9-point sequence runs automatically.

# 2. Run the tracker
python main.py
# Press 'c' to enter the calibration test, 'n' to advance through stimuli,
# 'c' again to finish and see the error plots.
```

### Keybindings in `main.py`

| Key | Action |
| --- | --- |
| `q` | quit |
| `d` | toggle debug overlay (gaze arrows on the webcam view) |
| `c` | toggle calibration-test mode (cycle stimuli and measure error) |
| `n` | advance to next test stimulus |
| `s` | toggle data-gathering mode (saves a gaze trace to `data/logs/`) |
| `r` | reset logs |

## Architecture

```
main.py                       # runtime loop + evaluation mode
src/
├── data_gathering.py         # records raw gaze data (data/raw_data/NAME/)
├── training.py               # CV, R2, loss-per-epoch graph, trains OLS + MLP
├── gaze_pipeline.py          # inference pipeline (features -> model -> screen)
├── landmarks.py              # MediaPipe wrapper, iris/eye index constants
├── gaze.py                   # feature extraction (4D normalized iris offset)
├── regression.py             # linear least-squares fit / apply
├── statistics.py             # error rate, mean/median error
├── plots.py                  # calibration-error and scatter plots
├── utility.py                # screen resolution, distance helpers
└── diagnostic.py             # prints calibration feature table + residuals
```

Each module is small and does one thing. `main.py` wires them together; nothing else depends on `main.py`.

## Pipeline design

### Feature extraction (`gaze.py`)

For each eye, let `C` be the iris center, `cx` and `cy` the midpoint of the eye corners and eyelids respectively, and `D` the inter-ocular distance (between the two eye centers). The per-eye feature is `(Cx − cx, Cy − cy) / D`. This gives a value that is:

- approximately scale-invariant to how far the user sits from the camera;
- stable under small face translations, because the reference is computed from landmarks around the same eye rather than a global screen coordinate.

The full feature vector is `(lx, ly, rx, ry)` — both eyes kept separate rather than averaged, so the regression can learn from small left/right asymmetries.

### Regression (`regression.py`)

With 9 calibration points and a 4D feature, the mapping to screen-x is fit as:

```
screen_x = w0 + w1·lx + w2·ly + w3·rx + w4·ry       (5 parameters)
```

Solved via `np.linalg.lstsq` over 9 equations and 5 unknowns. The system is deliberately over-determined (9 > 5) rather than exactly-determined (9 = 9), for reasons explained in the [Debugging log](#debugging-log-what-i-learned) below.

### Webcam frame is horizontally flipped

Raw webcam frames are mirror-reversed relative to how the user perceives their own movements. Both the calibration script and the main loop apply `cv2.flip(frame, 1)` — they *must* use the same convention, otherwise the mapping learned during calibration doesn't apply at test time.

## Evaluation protocol

The "error rate" reported at the end of a test session is the fraction of frames whose horizontal error exceeds 100 px. The naive evaluation ("press `n`, log every frame until the next `n`") over-counts errors because it includes the ~500 ms after each stimulus change when the user's eye hasn't yet saccaded to the new target.

The test mode applies a **30-frame settle window** after every stimulus change: those frames aren't logged. This follows standard practice in eye-tracking studies. Without the settle window, mean error ballooned from ~300 px to several thousand.

Both **mean** and **median** error are reported at the end of a session. In eye-tracking data the two can differ significantly — a few blink frames or landmark-detection failures produce large outliers that drag the mean up. The median is closer to what a human observer would judge as "typical" accuracy.

## Limitations

**Head pose is not compensated.** The calibration is valid only for the head position at the time of calibration. Movement of more than a few centimeters degrades accuracy sharply. Calibration must be re-run if the user shifts in their chair.

**No smoothing or filtering.** Per-frame predictions are emitted raw. A temporal filter (e.g., exponential moving average or a Kalman filter) would reduce visible jitter at the cost of added latency.

**Webcam dependency.** The iris landmarks are detected at the webcam's native resolution. A low-resolution or heavily-compressed webcam feed produces much noisier features.

## Debugging log: what I learned

This was a first computer-vision project, and the development process was substantially about diagnosing why an obvious approach didn't work. The commits show the progression. Summary of the useful bits:

**Homography wasn't the right model.** The initial version used `cv2.findHomography` to map gaze-feature space to screen space. Homography assumes a planar projective relationship; the iris-to-screen relationship isn't projective. Switching to a polynomial / linear regression over explicit features fit the data much better.

**A 9-parameter model on 9 calibration points is not regression, it's interpolation.** An early attempt fit a model with as many parameters as calibration points. Training residuals were zero, and test error was 6000+ pixels — textbook overfitting. Dropping to 5 parameters (over-determined with 9 points) gave a properly-smoothed fit whose test error tracks its training error.

**Signal quality must be measured, not assumed.** I initially tried to fix vertical gaze error by adding more features and more polynomial terms. Neither helped. The actual problem, visible only after printing values `calibration.py` was that vertical iris movement in normalized coordinates had a range of ~0.01 and a noise level of ~0.005. No regression technique extracts a signal that weak. The horizontal axis, by contrast, had a range-to-noise ratio of ~8:1, which is why horizontal works and vertical doesn't.

**Protocol errors look like model errors.** A test that measures error during saccades isn't measuring tracker accuracy — it's measuring the delay between stimulus change and fixation. Settle windows are a protocol fix, not a model fix.

**The model is sensitive on the experiment setup**. The previous implementation in calibration.py, to gather the data, showed, in a progressive order, visual stimuli organized in a 5x5 grid. The setup, as shown by the values printed from the diagnostic, showed that the model learned specifically that experimental setup, meaning the natural tilt that occurs when the stimuli are parsed from left to right, etc. Thus I swithced for a randomized calibration.

**Head position influences the iris value**. This problem occured almost immediately. The first model did not include yaw, pitch and roll values, obtained from the rotational matrix. This made the model sensitive to slight head tilts.

## Known issues

- `src/diagnostic.py` was written for an earlier two-axis version of the regression and unpacks two coefficient arrays. It will crash on the current one-axis `.npz` format. The feature-table output at the top of the script still works if invoked before the `apply_polynomial` call is reached.
- `src/calibration.py` contains a leftover `test_homography` function from the original homography pipeline. It is never called, but references variables that do not exist in the current module and should be deleted.

## Possible extensions

- **Vertical gaze via a pretrained model.** Swap the landmark-based feature extraction for a pretrained gaze-estimation network like L2CS-Net. Its output is gaze pitch/yaw in degrees rather than pixel offsets of a landmark, so the vertical signal is dramatically stronger. The 9-point calibration then only maps angles to screen coordinates, which is a well-conditioned linear problem.
- **Head-pose compensation.** MediaPipe's face landmarker can return a face-transformation matrix (disabled via `output_facial_transformation_matrixes=False` in `landmarks.py`). Including head rotation and translation as additional regression features would extend calibration validity beyond a single head position.
- **Temporal smoothing.** A one-line exponential moving average over the predicted screen-x would visibly reduce jitter.

## License

MIT.