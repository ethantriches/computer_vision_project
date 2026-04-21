import time
import cv2

from src.landmarks import make_landmarker, get_face_data
from src.gaze import extract_gaze_features_from_dict, FEATURE_DIM
from src.regression import load_coefficients, apply_polynomial
from src.filters import MultiOneEuroFilter
from src.OneEuroFilter import OneEuroFilter
f"""Eye-controlled ball-popping game.

Run from the project root:  python game.py

Rules:
    - A ball appears at a random position in the playable zone (upper 60% of
      screen, where horizontal gaze tracking is reliable).
    - Hold your gaze on the ball for DWELL_FRAMES consecutive frames to pop it.
    - A new ball spawns immediately after each pop.
    - The game lasts GAME_DURATION_S seconds.
    - At the end, your score is shown on screen and a KDE of gaze-to-ball
      distances is plotted.

Keys:
    s - start game
    q - quit / end game early
    d - toggle DEBUG overlay (iris markers on the webcam feed)
"""

import time
import cv2
import numpy as np

from src.landmarks import make_landmarker, get_face_data
from src.gaze import (extract_gaze_features_from_dict, FEATURE_DIM,
                      normalise_iris, calculate_pitch, calculate_yaw)
from src.regression import load_coefficients, apply_polynomial
from src.filters import MultiOneEuroFilter
from src.OneEuroFilter import OneEuroFilter
from src import utility, plots


# ── Tunable constants ───────────────────────────────────────────────────────

GAME_DURATION_S  = 60          # seconds per round
BALL_RADIUS      = 80          # px — large enough to be hittable at ~100px error
DWELL_FRAMES     = 9          # consecutive frames gaze must stay on ball to pop
                               # (~0.6 s at 30 fps; forgiving of brief drift)

# Playable zone: balls only spawn in the upper fraction of the screen where
# the horizontal tracker is reliable and Y jitter matters less.
PLAY_ZONE_FRAC   = 0.60

DEBUG            = False

# ── Colour palette ──────────────────────────────────────────────────────────
COL_BALL         = (220,  80,  60)   # blue-ish red
COL_DWELL        = ( 60, 200,  80)   # green fill when dwelling
COL_GAZE         = (  0, 255,   0)   # gaze cursor
COL_HUD          = (220, 220, 220)
COL_TIMER_WARN   = (  0, 120, 255)   # orange when < 10 s left


# ── Helpers ─────────────────────────────────────────────────────────────────

def _draw_hud(canvas, score, time_left):
    """Render score and countdown timer onto the game canvas."""
    cv2.putText(canvas, f"Score: {score}",
                (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, COL_HUD, 3)
    colour = COL_TIMER_WARN if time_left < 10 else COL_HUD
    cv2.putText(canvas, f"Time:  {int(time_left)}s",
                (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.4, colour, 3)


def _draw_ball(canvas, center, radius, dwell_frames, dwell_target):
    """Draw the ball with a dwell-progress arc around it.

    The arc sweeps from 0° to 360° as dwell_frames approaches dwell_target,
    giving clear visual feedback that a pop is about to happen.
    """
    center_trasformed = (int(center[0]),int(center[1]))
    cv2.circle(canvas, center_trasformed, radius, COL_BALL, -1)
    cv2.circle(canvas, center_trasformed, radius, (255, 255, 255), 2)

    if dwell_frames > 0:
        sweep = int(360 * dwell_frames / dwell_target)
        # cv2.ellipse angles: 0° = 3-o'clock, sweeps clockwise
        cv2.ellipse(canvas, center_trasformed, (radius + 8, radius + 8),
                    -90, 0, sweep, COL_DWELL, 5)


def _draw_gaze(canvas, px, py):
    """Draw a small crosshair cursor at the gaze position."""
    cv2.circle(canvas, (px, py), 10, COL_GAZE, -1)
    cv2.circle(canvas, (px, py),  10, (255, 255, 255), 1)


def _draw_end_screen(canvas, score, screen_w, screen_h):
    """Render the final score overlay on a dimmed canvas."""
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (screen_w, screen_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)

    label = f"Score: {score}"
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 3.0, 6
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
    cv2.putText(canvas, label,
                ((screen_w - tw) // 2, (screen_h + th) // 2),
                font, scale, (255, 255, 255), thickness)

    sub = "Press 's' to play again  |  'q' to quit"
    (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.putText(canvas, sub,
                ((screen_w - sw) // 2, (screen_h + th) // 2 + 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, COL_HUD, 2)


def _draw_debug(frame, face):
    """Overlay iris direction arrows on the webcam frame when DEBUG is on."""
    if face is None:
        return
    norm_L = normalise_iris(face["left_iris"],  face["lcL"], face["rcL"],
                            face["topL"], face["botL"])
    norm_R = normalise_iris(face["right_iris"], face["lcR"], face["rcR"],
                            face["topR"], face["botR"])
    if norm_L is None or norm_R is None:
        return
    length = 40
    for iris_pt, norm in ((face["left_iris"], norm_L),
                          (face["right_iris"], norm_R)):
        yaw_a   = calculate_yaw(norm[0])
        pitch_a = calculate_pitch(norm[1])
        end = (int(iris_pt[0] + length * np.sin(yaw_a)),
               int(iris_pt[1] - length * np.sin(pitch_a)))
        cv2.arrowedLine(frame, iris_pt, end, (0, 0, 255), 2)
        cv2.circle(frame, iris_pt, 4, (0, 255, 0), -1)
    cv2.putText(frame,
                f"yaw={np.degrees(face['yaw']):+.1f} "
                f"pitch={np.degrees(face['pitch']):+.1f} "
                f"roll={np.degrees(face['roll']):+.1f}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


# ── Main loop ────────────────────────────────────────────────────────────────

def run():
    global DEBUG

    SCREEN_WIDTH, SCREEN_HEIGHT = utility.get_screen_resolution()
    play_height = int(SCREEN_HEIGHT * PLAY_ZONE_FRAC)

    cap        = cv2.VideoCapture(0)
    landmarker = make_landmarker()
    model      = load_coefficients("data/calibration/poly_coeffs.npz")

    feature_filter = MultiOneEuroFilter(
        n=FEATURE_DIM, freq=30.0, mincutoff=1.0, beta=0.01,
    )
    oef_x = OneEuroFilter(freq=30.0, mincutoff=1.5, beta=0.02)
    oef_y = OneEuroFilter(freq=30.0, mincutoff=0.8, beta=0.015)

    # Game state
    game_active    = False
    game_over      = False
    game_start_t   = 0.0
    score          = 0
    ball_center    = None
    dwell_count    = 0            # consecutive frames gaze has been on ball
    distances_log  = []           # gaze-to-ball distance each active frame

    px, py = SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2   # last known gaze position

    cv2.namedWindow("Game", cv2.WINDOW_NORMAL)

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        frame      = cv2.flip(frame, 1)
        now        = time.perf_counter()
        canvas     = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)

        # ── Gaze estimation ─────────────────────────────────────────────────
        face     = get_face_data(frame, landmarker)
        features = extract_gaze_features_from_dict(face)

        if features is not None:
            filtered   = feature_filter(features, timestamp=now)
            mapped_x, mapped_y = apply_polynomial(filtered, model)
            # Clamp to screen bounds before filtering to avoid OEF windup on
            # values the physical screen can never show
            mapped_x = float(np.clip(mapped_x, 0, SCREEN_WIDTH  - 1))
            mapped_y = float(np.clip(mapped_y, 0, SCREEN_HEIGHT - 1))
            px = int(oef_x(mapped_x, timestamp=now))
            py = int(oef_y(mapped_y, timestamp=now))

        if DEBUG:
            _draw_debug(frame, face)

        # ── Game logic ──────────────────────────────────────────────────────
        if game_active:
            time_left = GAME_DURATION_S - (time.perf_counter() - game_start_t)

            if time_left <= 0:
                # Time's up
                game_active = False
                game_over   = True
            else:
                # Log gaze distance to ball every frame
                dist = utility.gaze_distance(px, py,
                                             ball_center[0], ball_center[1])
                distances_log.append(dist)

                # Dwell detection
                if utility.collision(ball_center, BALL_RADIUS, (px, py)):
                    dwell_count += 1
                else:
                    dwell_count = 0

                if dwell_count >= DWELL_FRAMES:
                    score      += 1
                    dwell_count = 0
                    ball_center = utility.random_coordinate(
                        SCREEN_WIDTH, play_height,
                    )

                # Draw ball and HUD
                _draw_ball(canvas, ball_center, BALL_RADIUS,
                           dwell_count, DWELL_FRAMES)
                _draw_hud(canvas, score, time_left)
                _draw_gaze(canvas, px, py)

        elif game_over:
            _draw_end_screen(canvas, score, SCREEN_WIDTH, SCREEN_HEIGHT)

        else:
            # Idle: show instructions
            cv2.putText(canvas, "Press 's' to start",
                        (SCREEN_WIDTH // 2 - 220, SCREEN_HEIGHT // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, COL_HUD, 3)

        # ── Webcam picture-in-picture (top-right corner) ─────────────────
        h, w = frame.shape[:2]
        pip_w, pip_h = 320, 240
        pip = cv2.resize(frame, (pip_w, pip_h))
        canvas[10:10 + pip_h, SCREEN_WIDTH - pip_w - 10:SCREEN_WIDTH - 10] = pip

        cv2.imshow("Game", canvas)

        # ── Key handling ────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            if game_active:
                game_active = False
                game_over   = True
            else:
                break

        if key == ord("s"):
            # Start or restart
            game_active  = True
            game_over    = False
            game_start_t = time.perf_counter()
            score        = 0
            dwell_count  = 0
            distances_log = []
            ball_center  = utility.random_coordinate(SCREEN_WIDTH, play_height)
            feature_filter.reset()
            oef_x.reset()
            oef_y.reset()

        if key == ord("d"):
            DEBUG = not DEBUG

        if cv2.getWindowProperty("Game", cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()

    # ── Post-game analytics ─────────────────────────────────────────────────
    if distances_log:
        print(f"\nFinal score : {score}")
        print(f"Frames logged : {len(distances_log)}")
        print(f"Mean gaze-to-ball distance : "
              f"{float(np.mean(distances_log)):.1f} px")
        plots.plot_KDE(distances_log)


if __name__ == "__main__":
    run()