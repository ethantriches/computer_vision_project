import argparse
import cv2
import numpy as np

from src.landmarks import make_landmarker, get_iris_positions
from src.gaze import normalise_iris, calculate_pitch, calculate_yaw
from src.calibration import run_calibration, test_homography


def run_gaze(landmarker, cap):
    """Show live gaze direction arrows on the webcam feed."""
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        left, right, lcL, rcL, lcR, rcR, topL, botL, topR, botR = get_iris_positions(frame, landmarker)

        if left and right:
            cv2.circle(frame, left,  5, (0, 255, 0), -1)
            cv2.circle(frame, right, 5, (0, 255, 0), -1)

            norm_L = normalise_iris(left,  lcL, rcL, topL, botL)
            norm_R = normalise_iris(right, lcR, rcR, topR, botR)

            if norm_L is not None and norm_R is not None:
                pitch_L = calculate_pitch(norm_L[1])
                pitch_R = calculate_pitch(norm_R[1])
                yaw_L   = calculate_yaw(norm_L[0])
                yaw_R   = calculate_yaw(norm_R[0])

                length = 50
                end_L = (int(left[0]  + length * np.sin(yaw_L)),  int(left[1]  - length * np.sin(pitch_L)))
                end_R = (int(right[0] + length * np.sin(yaw_R)),  int(right[1] - length * np.sin(pitch_R)))

                cv2.arrowedLine(frame, left,  end_L, (0, 0, 255), 2)
                cv2.arrowedLine(frame, right, end_R, (0, 0, 255), 2)

        cv2.imshow('Gaze', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        if cv2.getWindowProperty('Gaze', cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Eye gaze tracker")
    parser.add_argument(
        '--mode',
        choices=['gaze', 'calibrate', 'test'],
        default='gaze',
        help=(
            "gaze     – show gaze direction arrows on the webcam feed (default)\n"
            "calibrate – run 9-point calibration and save homography\n"
            "test      – verify the saved homography with a live gaze dot"
        )
    )
    args = parser.parse_args()

    landmarker = make_landmarker()
    cap = cv2.VideoCapture(0)

    try:
        if args.mode == 'calibrate':
            run_calibration(landmarker, cap)
        elif args.mode == 'test':
            test_homography(landmarker, cap)
        else:
            run_gaze(landmarker, cap)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
