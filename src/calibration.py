import cv2
import mediapipe as mp
import utility
import urllib.request
import os
import numpy as np
import os

MODEL_PATH = "face_landmarker.task"

# Download model if not present
if not os.path.exists(MODEL_PATH):
    print("Downloading face landmarker model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        MODEL_PATH
    )
    print("Done.")

# Iris indices
# Person's LEFT eye (appears on RIGHT side of image)
LEFT_IRIS    = [474, 475, 476, 477]
LEFT_CORNER  = (263, 362)
LEFT_TOP     = 386   # left eye upper lid
LEFT_BOTTOM  = 374   # left eye lower lid

# Person's RIGHT eye (appears on LEFT side of image)
RIGHT_IRIS   = [469, 470, 471, 472]
RIGHT_CORNER = (33, 133)
RIGHT_TOP    = 159   # right eye upper lid
RIGHT_BOTTOM = 145   # right eye lower lid

# Screen dimensions (for normalization reference)
SCREEN_WIDTH, SCREEN_HEIGHT = utility.get_screen_resolution()

# Calibration parameters
FRAME_TO_SKIP = 10 # Number of frames to skip before taking a calibration sample
FRAME_TO_COLLECT = 50 # Number of frames to collect for calibration

LIST_OF_POINTS = [[0.1, 0.1], [0.5, 0.1], [0.9, 0.1], [0.1, 0.5], [0.5, 0.5], [0.9, 0.5], [0.1, 0.9], [0.5, 0.9], [0.9, 0.9]]

POINTS_FOR_CALIBRATION = np.array(LIST_OF_POINTS, dtype = np.float32)

def to_pixel_coordinates(norm_x, norm_y):
    pixel_x = int(norm_x * SCREEN_WIDTH)
    pixel_y = int(norm_y * SCREEN_HEIGHT)
    return pixel_x, pixel_y

if __name__ == "__main__":
    from landmarks import make_landmarker, get_iris_positions
    from gaze import normalise_iris, calculate_pitch, calculate_yaw

    landmarker = make_landmarker()
    cap = cv2.VideoCapture(0)
    
    calibration_matrix = np.zeros((len(LIST_OF_POINTS), 2), dtype=np.float32)
    calibrating = False
    current_point = 0
    collecting = False
    collect_frame_count = 0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        
        canvas = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)
        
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

            cv2.arrowedLine(canvas, (int(center_L[0]), int(center_L[1])), end_L, (0, 0, 255), 2)
            cv2.arrowedLine(canvas, (int(center_R[0]), int(center_R[1])), end_R, (0, 0, 255), 2)
            
            gaze_x = (yaw_L + yaw_R) / 2
            gaze_y = (pitch_L + pitch_R) / 2
            
            if calibrating and current_point < len(LIST_OF_POINTS):
            
                # draw current target dot
                target = to_pixel_coordinates(LIST_OF_POINTS[current_point][0],
                                                LIST_OF_POINTS[current_point][1])
            
                cv2.circle(canvas, target, 10, (255, 0, 0), -1)

                # collect frames
                if collecting:
                    if collect_frame_count < FRAME_TO_SKIP:
                        collect_frame_count += 1  # skip settling frames
                        
                    elif collect_frame_count < FRAME_TO_SKIP + FRAME_TO_COLLECT:
                        calibration_matrix[current_point] += np.array([gaze_x, gaze_y])
                        collect_frame_count += 1
                        
                    elif collect_frame_count == FRAME_TO_SKIP + FRAME_TO_COLLECT:
                        
                        calibration_matrix[current_point] /= FRAME_TO_COLLECT  # average
                        current_point += 1
                        collect_frame_count = 0
                        # collecting stays True → immediately starts next poin
                
                if current_point == len(LIST_OF_POINTS):
                    calibrating = False
                    collecting = False
                    print("Calibration complete!")
                    print("Calibration matrix (gaze_x, gaze_y) for each target point:")
                    if not os.path.exists("data/calibration"):
                        os.makedirs("data/calibration")
                    np.save("data/calibration/calibration_matrix.npy", calibration_matrix)
                    
                    # Use OpenCV's findHomography to compute the homography matrix
                    H, _ = cv2.findHomography(calibration_matrix, POINTS_FOR_CALIBRATION)
                    
                    np.save("data/calibration/homography.npy", H)
                    print("Calibration complete! Homography saved.")

        cv2.imshow('Calibration', canvas)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):       # start calibration
            calibrating = True
            current_point = 0
            collecting = True  # start collecting for first point immediately

        if key == ord('c') and calibrating and not collecting:
            collecting = True  # user confirms they are fixating → start collecting
            collect_frame_count = 0

        if key == ord('q'):     # end calibration
            break
            
        if cv2.getWindowProperty('Calibration', cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
