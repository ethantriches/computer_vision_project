import cv2
import numpy as np

from src.landmarks import make_landmarker, get_iris_positions
from src.gaze import normalise_iris, calculate_pitch, calculate_yaw

landmarker = make_landmarker()
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break

    left, right, lcL, rcL, lcR, rcR, topL, botL, topR, botR = get_iris_positions(frame, landmarker)

    if left and right:
        cv2.circle(frame, left,  5, (0, 255, 0),   -1)  # left iris center - green
        cv2.circle(frame, right, 5, (0, 255, 0),   -1)  # right iris center - green

        center_L = left
        center_R = right

        norm_L = normalise_iris(left,  lcL, rcL, topL, botL)
        norm_R = normalise_iris(right, lcR, rcR, topR, botR)
        
        if norm_L == None or norm_R == None:
            continue

        print(f"norm_l:{norm_L}  norm_r:{norm_R}")

        pitch_L = calculate_pitch(norm_L[1])
        pitch_R = calculate_pitch(norm_R[1])
        yaw_L   = calculate_yaw(norm_L[0])
        yaw_R   = calculate_yaw(norm_R[0])
        

        length = 50

        # End points in pixel space, starting from iris center
        end_L = (int(center_L[0] + length * np.sin(yaw_L)),
                int(center_L[1] - length * np.sin(pitch_L)))

        end_R = (int(center_R[0] + length * np.sin(yaw_R)),
                int(center_R[1] - length * np.sin(pitch_R)))

        cv2.arrowedLine(frame, (int(center_L[0]), int(center_L[1])), end_L, (0, 0, 255), 2)
        cv2.arrowedLine(frame, (int(center_R[0]), int(center_R[1])), end_R, (0, 0, 255), 2)

    cv2.imshow('Gaze', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
    if cv2.getWindowProperty('Gaze', cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()