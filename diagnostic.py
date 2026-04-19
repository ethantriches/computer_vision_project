"""Diagnose what went wrong with calibration.

Run from project root:  python -m src.diagnose
"""

import numpy as np
from src.regression import load_coefficients, apply_polynomial
from src import utility


def main():
    try:
        features = np.load("data/calibration/calibration_features.npy")
    except FileNotFoundError:
        print("No calibration_features.npy found. Re-run calibration first.")
        return
    coeffs_x, coeffs_y = load_coefficients("data/calibration/poly_coeffs.npz")

    SW, SH = utility.get_screen_resolution()
    print(f"Screen resolution: {SW} x {SH}")
    print()

    LIST_OF_POINTS = [
        [0.1, 0.1], [0.5, 0.1], [0.9, 0.1],
        [0.1, 0.5], [0.5, 0.5], [0.9, 0.5],
        [0.1, 0.9], [0.5, 0.9], [0.9, 0.9],
    ]
    targets_px = np.array(
        [[x * SW, y * SH] for x, y in LIST_OF_POINTS], dtype=np.float64
    )

    print("=" * 72)
    print("1. RAW 4D GAZE FEATURES PER CALIBRATION POINT")
    print("=" * 72)
    print("Each row = (left_x, left_y, right_x, right_y), normalized by inter-ocular")
    print("distance. When looking LEFT, both *_x values should DECREASE together.")
    print("When looking DOWN, both *_y values should INCREASE together.")
    print()
    labels = ["top-L", "top-C", "top-R",
              "mid-L", "mid-C", "mid-R",
              "bot-L", "bot-C", "bot-R"]
    print(f"{'Target':<8} {'lx':>10} {'ly':>10} {'rx':>10} {'ry':>10}")
    print("-" * 52)
    for label, row in zip(labels, features):
        print(f"{label:<8} {row[0]:>10.4f} {row[1]:>10.4f} "
              f"{row[2]:>10.4f} {row[3]:>10.4f}")

    # Use left-eye X for direction checks
    left_col_x = features[[0, 3, 6], 0].mean()
    right_col_x = features[[2, 5, 8], 0].mean()
    top_row_y = features[[0, 1, 2], 1].mean()
    bot_row_y = features[[6, 7, 8], 1].mean()

    print()
    print(f"Horizontal: left targets lx={left_col_x:+.4f}, "
          f"right targets lx={right_col_x:+.4f}   "
          f"(right should be > left)")
    print(f"Vertical:   top targets ly={top_row_y:+.4f}, "
          f"bot targets ly={bot_row_y:+.4f}   "
          f"(bot should be > top)")
    print()
    if left_col_x >= right_col_x:
        print("  [!!] Horizontal direction is STILL BACKWARDS. If the camera flip is "
              "active, you may have double-flipped. Try removing cv2.flip from both "
              "calibration.py and main.py.")
    else:
        print("  OK: horizontal direction correct.")
    if top_row_y >= bot_row_y:
        print("  [!!] Vertical direction is backwards.")
    else:
        print("  OK: vertical direction correct.")

    print()
    print("=" * 72)
    print("2. FIT RESIDUALS")
    print("=" * 72)
    residuals = []
    for g, t in zip(features, targets_px):
        px, py = apply_polynomial(g, coeffs_x, coeffs_y)
        d = np.hypot(px - t[0], py - t[1])
        residuals.append(d)
        print(f"  target ({int(t[0]):>5},{int(t[1]):>5})  ->  "
              f"predicted ({int(px):>5},{int(py):>5})  residual {d:>6.0f} px")
    residuals = np.array(residuals)
    print()
    print(f"Mean residual: {residuals.mean():.1f} px   Max: {residuals.max():.1f} px")
    if residuals.mean() < 30:
        print("  OK: polynomial fits the calibration points tightly.")
    elif residuals.mean() < 100:
        print("  [!] Moderate fit. Might be acceptable; head stability during test "
              "will determine real accuracy.")
    else:
        print("  [!!] Poor fit. Calibration samples are noisy or inconsistent.")


if __name__ == "__main__":
    main()