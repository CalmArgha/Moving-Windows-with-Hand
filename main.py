import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Initialize the hand tracking model
hands = mp_hands.Hands(
    static_image_mode=False,       # False for video stream, True for single images
    max_num_hands=2,               # Maximum number of hands to detect
    model_complexity=1,            # 0 (faster) or 1 (more accurate)
    min_detection_confidence=0.5,  # Minimum confidence for initial detection
    min_tracking_confidence=0.5    # Minimum confidence for landmark tracking
)
cam = cv2.VideoCapture(0)
fourcc = cv2.VideoWriter_fourcc(*'MJPG')
cam.set(cv2.CAP_PROP_FOURCC, fourcc)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)

frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define the codec and create VideoWriter object


while True:
    ret, frame = cam.read()
    frame = cv2.flip(frame,1)
    frame = cv2.resize(frame, (1280,720))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    if results.multi_hand_landmarks is not None:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        for tracked_hand in results.multi_hand_landmarks:
            finger_tip = tracked_hand.landmark[8]
            screen_x = int(finger_tip.x * frame_width)
            screen_y = int(finger_tip.y * frame_height)
            print(screen_x, screen_y)
    cv2.imshow('Camera', frame)
    
    # Press 'q' to exit the loop
    if cv2.waitKey(1) == ord('q'):
        break

# Release the capture and writer objects
cam.release()
cv2.destroyAllWindows()