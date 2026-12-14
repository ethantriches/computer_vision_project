"""Eye-controlled ball-popping game.

Run from the project root:  python -m src.game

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

from src import utility, plots
from src.calibration import Calibration
from src.gaze import draw_debug_overlay


class Game:
    GAME_DURATION_S = 60     # seconds per round
    BALL_RADIUS = 80         # px — large enough to be hittable at ~100px error
    DWELL_FRAMES = 9         # consecutive frames gaze must stay on ball (~0.3 s at 30 fps)

    # Balls only spawn in the upper fraction of the screen, where Y jitter
    # matters less.
    PLAY_ZONE_FRAC = 0.60

    COL_BALL = (220, 80, 60)
    COL_DWELL = (60, 200, 80)       # green arc when dwelling
    COL_GAZE = (0, 255, 0)
    COL_HUD = (220, 220, 220)
    COL_TIMER_WARN = (0, 120, 255)  # orange when < 10 s left

    def __init__(self, calibration: Calibration):
        self.calibration = calibration
        self.screen_width = calibration.screen_width
        self.screen_height = calibration.screen_height
        self.play_height = int(self.screen_height * self.PLAY_ZONE_FRAC)

        self.debug = False
        self.active = False
        self.over = False
        self.start_time = 0.0
        self.score = 0
        self.ball_center = None
        self.dwell_count = 0         # consecutive frames gaze has been on ball
        self.distances_log = []      # gaze-to-ball distance each active frame
        # last known gaze position
        self.gaze_pos = (self.screen_width // 2, self.screen_height // 2)

    # --- Drawing -----------------------------------------------------------

    def _draw_hud(self, canvas, time_left):
        cv2.putText(canvas, f"Score: {self.score}",
                    (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, self.COL_HUD, 3)
        colour = self.COL_TIMER_WARN if time_left < 10 else self.COL_HUD
        cv2.putText(canvas, f"Time:  {int(time_left)}s",
                    (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.4, colour, 3)

    def _draw_ball(self, canvas):
        """Draw the ball with a dwell-progress arc sweeping 0-360 degrees."""
        centre = (int(self.ball_center[0]), int(self.ball_center[1]))
        cv2.circle(canvas, centre, self.BALL_RADIUS, self.COL_BALL, -1)
        cv2.circle(canvas, centre, self.BALL_RADIUS, (255, 255, 255), 2)
        if self.dwell_count > 0:
            sweep = int(360 * self.dwell_count / self.DWELL_FRAMES)
            # cv2.ellipse angles: 0 deg = 3-o'clock, sweeps clockwise
            cv2.ellipse(canvas, centre, (self.BALL_RADIUS + 8, self.BALL_RADIUS + 8),
                        -90, 0, sweep, self.COL_DWELL, 5)

    def _draw_gaze(self, canvas):
        cv2.circle(canvas, self.gaze_pos, 10, self.COL_GAZE, -1)
        cv2.circle(canvas, self.gaze_pos, 10, (255, 255, 255), 1)

    def _draw_end_screen(self, canvas):
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (self.screen_width, self.screen_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)

        label = f"Score: {self.score}"
        font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 3.0, 6
        (text_w, text_h), _ = cv2.getTextSize(label, font, scale, thickness)
        cv2.putText(canvas, label,
                    ((self.screen_width - text_w) // 2, (self.screen_height + text_h) // 2),
                    font, scale, (255, 255, 255), thickness)

        sub = "Press 's' to play again  |  'q' to quit"
        (sub_w, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.putText(canvas, sub,
                    ((self.screen_width - sub_w) // 2, (self.screen_height + text_h) // 2 + 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, self.COL_HUD, 2)

    # --- Game logic --------------------------------------------------------

    def _spawn_ball(self):
        self.ball_center = utility.random_coordinate(self.screen_width, self.play_height)

    def _start(self):
        self.active = True
        self.over = False
        self.start_time = time.perf_counter()
        self.score = 0
        self.dwell_count = 0
        self.distances_log = []
        self._spawn_ball()
        self.calibration.reset_filters()

    def _update_and_draw(self, canvas):
        """Advance one frame of play and draw it."""
        time_left = self.GAME_DURATION_S - (time.perf_counter() - self.start_time)
        if time_left <= 0:
            self.active = False
            self.over = True
            return

        self.distances_log.append(
            utility.gaze_distance(*self.gaze_pos, *self.ball_center))

        if utility.collision(self.ball_center, self.BALL_RADIUS, self.gaze_pos):
            self.dwell_count += 1
        else:
            self.dwell_count = 0

        if self.dwell_count >= self.DWELL_FRAMES:
            self.score += 1
            self.dwell_count = 0
            self._spawn_ball()

        self._draw_ball(canvas)
        self._draw_hud(canvas, time_left)
        self._draw_gaze(canvas)

    def _handle_key(self, key) -> bool:
        """Apply a keypress. Returns False when the loop should stop."""
        if key == ord("q"):
            if not self.active:
                return False
            self.active = False
            self.over = True
        if key == ord("s"):
            self._start()
        if key == ord("d"):
            self.debug = not self.debug
        return True

    # --- Main loop ---------------------------------------------------------

    def run(self):
        cap = cv2.VideoCapture(0)
        cv2.namedWindow("Game", cv2.WINDOW_NORMAL)

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            canvas = np.zeros((self.screen_height, self.screen_width, 3), dtype=np.uint8)

            # Clamp to the screen before filtering to avoid OEF windup
            face, gaze_pos = self.calibration.track(frame, clip=True)
            if gaze_pos is not None:
                self.gaze_pos = gaze_pos
            if self.debug:
                draw_debug_overlay(frame, face, length=40)

            if self.active:
                self._update_and_draw(canvas)
            elif self.over:
                self._draw_end_screen(canvas)
            else:
                cv2.putText(canvas, "Press 's' to start",
                            (self.screen_width // 2 - 220, self.screen_height // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, self.COL_HUD, 3)

            # Webcam picture-in-picture (top-right corner)
            pip_w, pip_h = 320, 240
            pip = cv2.resize(frame, (pip_w, pip_h))
            canvas[10:10 + pip_h, self.screen_width - pip_w - 10:self.screen_width - 10] = pip

            cv2.imshow("Game", canvas)

            if not self._handle_key(cv2.waitKey(1) & 0xFF):
                break
            if cv2.getWindowProperty("Game", cv2.WND_PROP_VISIBLE) < 1:
                break

        cap.release()
        cv2.destroyAllWindows()

        if self.distances_log:
            print(f"\nFinal score : {self.score}")
            print(f"Frames logged : {len(self.distances_log)}")
            print(f"Mean gaze-to-ball distance : "
                  f"{float(np.mean(self.distances_log)):.1f} px")
            plots.plot_KDE(self.distances_log)


if __name__ == "__main__":
    Game(Calibration.load()).run()
