import cv2
from src.landmarks import make_landmarker, get_iris_positions

landmarker = make_landmarker()
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break

    left, right = get_iris_positions(frame, landmarker)

    if left and right:
        cv2.circle(frame, left,  4, (0, 255, 0), -1)
        cv2.circle(frame, right, 4, (0, 255, 0), -1)
        print(f"Left iris: {left} | Right iris: {right}")

    cv2.imshow('Gaze', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
    if cv2.getWindowProperty('Gaze', cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()