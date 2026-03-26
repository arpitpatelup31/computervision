import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import os
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Camera setup
cap = cv2.VideoCapture(0)

# Screen size
screen_w, screen_h = pyautogui.size()

# Disable pyautogui fail-safe
pyautogui.FAILSAFE = False

# Setup Hand Landmarker
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hand_landmarker.task')
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)

# Hand connections for drawing
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

# Click cooldown to prevent rapid repeated clicks
click_cooldown = 0.5  # seconds
last_click_time = 0

# Scroll tracking
prev_scroll_y = None


def draw_landmarks(img, landmarks, w, h):
    """Draw hand landmarks and connections on the image."""
    for start_idx, end_idx in HAND_CONNECTIONS:
        x1 = int(landmarks[start_idx].x * w)
        y1 = int(landmarks[start_idx].y * h)
        x2 = int(landmarks[end_idx].x * w)
        y2 = int(landmarks[end_idx].y * h)
        cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)


def is_finger_up(landmarks, tip_idx, pip_idx):
    """Check if a finger is raised (tip is above PIP joint)."""
    return landmarks[tip_idx].y < landmarks[pip_idx].y


def is_thumb_up(landmarks):
    """Check if thumb is extended (tip is to the right of IP joint for right hand)."""
    return abs(landmarks[4].x - landmarks[3].x) > 0.02


def get_fingers_up(landmarks):
    """Returns list of which fingers are up: [index, middle, ring, pinky]."""
    return [
        is_finger_up(landmarks, 8, 6),   # Index
        is_finger_up(landmarks, 12, 10), # Middle
        is_finger_up(landmarks, 16, 14), # Ring
        is_finger_up(landmarks, 20, 18), # Pinky
    ]


while True:
    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = detector.detect(mp_image)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            draw_landmarks(img, hand_landmarks, w, h)

            fingers = get_fingers_up(hand_landmarks)
            index_up = fingers[0]
            middle_up = fingers[1]
            ring_up = fingers[2]
            pinky_up = fingers[3]

            # Index finger tip for cursor position
            ix = int(hand_landmarks[8].x * w)
            iy = int(hand_landmarks[8].y * h)

            # Convert to screen coordinates
            screen_x = np.interp(ix, [0, w], [0, screen_w])
            screen_y = np.interp(iy, [0, h], [0, screen_h])

            # Move mouse with index finger
            pyautogui.moveTo(screen_x, screen_y)

            current_time = time.time()

            # --- GESTURE DETECTION ---

            # SCROLL: Index + Middle fingers up (others down)
            if index_up and middle_up and not ring_up and not pinky_up:
                mid_y = hand_landmarks[12].y * h  # middle finger tip y
                if prev_scroll_y is not None:
                    delta = prev_scroll_y - mid_y  # positive = moved up
                    if abs(delta) > 5:
                        scroll_amount = int(delta / 5)
                        pyautogui.scroll(scroll_amount)
                prev_scroll_y = mid_y
                cv2.putText(img, "SCROLL", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            # RIGHT CLICK: Only index finger up
            elif index_up and not middle_up and not ring_up and not pinky_up:
                if current_time - last_click_time > click_cooldown:
                    pyautogui.rightClick()
                    last_click_time = current_time
                cv2.putText(img, "RIGHT CLICK", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                prev_scroll_y = None

            # LEFT CLICK: Only middle finger up
            elif middle_up and not index_up and not ring_up and not pinky_up:
                if current_time - last_click_time > click_cooldown:
                    pyautogui.click()
                    last_click_time = current_time
                cv2.putText(img, "LEFT CLICK", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                prev_scroll_y = None

            else:
                prev_scroll_y = None
    else:
        prev_scroll_y = None

    cv2.imshow("Virtual Mouse", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()