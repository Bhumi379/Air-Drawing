import cv2
import numpy as np
import os
import time
from collections import deque

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# --- Hand Landmark Indices ---
INDEX_FINGER_TIP = 8
INDEX_FINGER_PIP = 6
MIDDLE_FINGER_TIP = 12
MIDDLE_FINGER_PIP = 10
RING_FINGER_TIP = 16
RING_FINGER_PIP = 14
PINKY_TIP = 20
PINKY_PIP = 18
THUMB_TIP = 4
THUMB_IP = 3

# --- Color Palette (BGR) ---
COLORS = {
    "Blue": (255, 0, 0),
    "Green": (0, 255, 0),
    "Red": (0, 0, 255),
    "Yellow": (0, 255, 255),
    "White": (255, 255, 255),
}
COLOR_NAMES = list(COLORS.keys())
ERASER_COLOR = (0, 0, 0)

# --- Drawing State ---
draw_color = COLORS["Blue"]
brush_thickness = 4
strokes = []  # list of (color, thickness, deque_of_points)
current_stroke = None
is_drawing = False

# --- UI Layout ---
TOOLBAR_HEIGHT = 60
BUTTON_WIDTH = 80
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_drawings")
os.makedirs(SAVE_DIR, exist_ok=True)

# --- Latest detection result (updated by callback) ---
latest_result = None
latest_result_timestamp = 0


def on_result(result, output_image, timestamp_ms):
    global latest_result, latest_result_timestamp
    latest_result = result
    latest_result_timestamp = timestamp_ms


def is_index_finger_up(landmarks):
    """Check if ONLY the index finger is raised (drawing gesture)."""
    index_up = landmarks[INDEX_FINGER_TIP].y < landmarks[INDEX_FINGER_PIP].y
    middle_down = landmarks[MIDDLE_FINGER_TIP].y > landmarks[MIDDLE_FINGER_PIP].y
    ring_down = landmarks[RING_FINGER_TIP].y > landmarks[RING_FINGER_PIP].y
    pinky_down = landmarks[PINKY_TIP].y > landmarks[PINKY_PIP].y
    return index_up and middle_down and ring_down and pinky_down


def is_two_fingers_up(landmarks):
    """Check if index + middle are up (selection / pause gesture)."""
    index_up = landmarks[INDEX_FINGER_TIP].y < landmarks[INDEX_FINGER_PIP].y
    middle_up = landmarks[MIDDLE_FINGER_TIP].y < landmarks[MIDDLE_FINGER_PIP].y
    ring_down = landmarks[RING_FINGER_TIP].y > landmarks[RING_FINGER_PIP].y
    pinky_down = landmarks[PINKY_TIP].y > landmarks[PINKY_PIP].y
    return index_up and middle_up and ring_down and pinky_down


def draw_toolbar(image, selected_color, thickness):
    """Draw the color palette + controls toolbar at the top of the frame."""
    h, w = image.shape[:2]
    cv2.rectangle(image, (0, 0), (w, TOOLBAR_HEIGHT), (40, 40, 40), -1)

    for i, name in enumerate(COLOR_NAMES):
        x1 = i * BUTTON_WIDTH + 5
        y1 = 5
        x2 = x1 + BUTTON_WIDTH - 10
        y2 = TOOLBAR_HEIGHT - 5
        color = COLORS[name]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
        if color == selected_color:
            cv2.rectangle(image, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (255, 255, 255), 2)
        cv2.putText(image, name, (x1 + 5, y2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)

    ex1 = len(COLOR_NAMES) * BUTTON_WIDTH + 5
    cv2.rectangle(image, (ex1, 5), (ex1 + BUTTON_WIDTH - 10, TOOLBAR_HEIGHT - 5), (200, 200, 200), -1)
    if selected_color == ERASER_COLOR:
        cv2.rectangle(image, (ex1 - 2, 3), (ex1 + BUTTON_WIDTH - 8, TOOLBAR_HEIGHT - 3), (255, 255, 255), 2)
    cv2.putText(image, "Eraser", (ex1 + 5, TOOLBAR_HEIGHT - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)

    cx1 = (len(COLOR_NAMES) + 1) * BUTTON_WIDTH + 5
    cv2.rectangle(image, (cx1, 5), (cx1 + BUTTON_WIDTH - 10, TOOLBAR_HEIGHT - 5), (0, 0, 180), -1)
    cv2.putText(image, "Clear", (cx1 + 10, TOOLBAR_HEIGHT - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    sx1 = (len(COLOR_NAMES) + 2) * BUTTON_WIDTH + 5
    cv2.rectangle(image, (sx1, 5), (sx1 + BUTTON_WIDTH - 10, TOOLBAR_HEIGHT - 5), (0, 140, 0), -1)
    cv2.putText(image, "Save", (sx1 + 12, TOOLBAR_HEIGHT - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    tx1 = (len(COLOR_NAMES) + 3) * BUTTON_WIDTH + 15
    cv2.putText(image, f"Size: {thickness}", (tx1, TOOLBAR_HEIGHT - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(image, "+/- keys", (tx1, TOOLBAR_HEIGHT - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180, 180, 180), 1)

    gx = w - 280
    cv2.putText(image, "Index: Draw | 2 Fingers: Select | Fist: Pause",
                (gx, TOOLBAR_HEIGHT - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180, 180, 180), 1)


def check_toolbar_click(x, y):
    """Check if a point is within a toolbar button and return the action."""
    if y > TOOLBAR_HEIGHT:
        return None

    for i, name in enumerate(COLOR_NAMES):
        x1 = i * BUTTON_WIDTH + 5
        x2 = x1 + BUTTON_WIDTH - 10
        if x1 <= x <= x2:
            return ("color", COLORS[name])

    ex1 = len(COLOR_NAMES) * BUTTON_WIDTH + 5
    if ex1 <= x <= ex1 + BUTTON_WIDTH - 10:
        return ("color", ERASER_COLOR)

    cx1 = (len(COLOR_NAMES) + 1) * BUTTON_WIDTH + 5
    if cx1 <= x <= cx1 + BUTTON_WIDTH - 10:
        return ("clear", None)

    sx1 = (len(COLOR_NAMES) + 2) * BUTTON_WIDTH + 5
    if sx1 <= x <= sx1 + BUTTON_WIDTH - 10:
        return ("save", None)

    return None


def render_canvas(canvas, strokes_list):
    """Draw all strokes onto the canvas."""
    canvas[:] = 0
    for color, thickness, points in strokes_list:
        pts = list(points)
        for i in range(1, len(pts)):
            if pts[i - 1] is None or pts[i] is None:
                continue
            cv2.line(canvas, pts[i - 1], pts[i], color, thickness)


def save_drawing(canvas):
    """Save the current canvas as a PNG file."""
    count = len(os.listdir(SAVE_DIR))
    filename = os.path.join(SAVE_DIR, f"drawing_{count + 1}.png")
    cv2.imwrite(filename, canvas)
    return filename


def draw_hand_landmarks(image, landmarks, w, h):
    """Draw hand landmarks and connections on the image."""
    CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),       # thumb
        (0, 5), (5, 6), (6, 7), (7, 8),       # index
        (0, 9), (9, 10), (10, 11), (11, 12),  # middle
        (0, 13), (13, 14), (14, 15), (15, 16), # ring
        (0, 17), (17, 18), (18, 19), (19, 20), # pinky
        (5, 9), (9, 13), (13, 17),             # palm
    ]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for start, end in CONNECTIONS:
        cv2.line(image, points[start], points[end], (0, 255, 0), 2)

    for px, py in points:
        cv2.circle(image, (px, py), 4, (0, 0, 255), -1)


# --- Setup MediaPipe HandLandmarker ---
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.LIVE_STREAM,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    result_callback=on_result,
)

# --- Main Loop ---
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

success, test_frame = cap.read()
if success:
    h, w = test_frame.shape[:2]
else:
    h, w = 720, 1280

canvas = np.zeros((h, w, 3), dtype=np.uint8)
status_text = ""
status_timer = 0
frame_timestamp = 0

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        success, image = cap.read()
        if not success:
            break

        image = cv2.flip(image, 1)
        h, w = image.shape[:2]

        # Convert to MediaPipe Image and detect
        rgb_frame = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        frame_timestamp += 33  # ~30fps
        landmarker.detect_async(mp_image, frame_timestamp)

        finger_x, finger_y = 0, 0

        if latest_result and latest_result.hand_landmarks:
            for hand_landmarks in latest_result.hand_landmarks:
                index_tip = hand_landmarks[INDEX_FINGER_TIP]
                finger_x = int(index_tip.x * w)
                finger_y = int(index_tip.y * h)

                # --- Gesture: Index finger only = DRAW ---
                if is_index_finger_up(hand_landmarks):
                    if finger_y > TOOLBAR_HEIGHT:
                        if not is_drawing:
                            current_stroke = (draw_color, brush_thickness, deque())
                            strokes.append(current_stroke)
                            is_drawing = True
                        current_stroke[2].append((finger_x, finger_y))
                    else:
                        is_drawing = False
                        current_stroke = None

                # --- Gesture: Two fingers up = SELECT ---
                elif is_two_fingers_up(hand_landmarks):
                    is_drawing = False
                    current_stroke = None
                    action = check_toolbar_click(finger_x, finger_y)
                    if action:
                        if action[0] == "color":
                            draw_color = action[1]
                            name = [k for k, v in COLORS.items() if v == draw_color]
                            status_text = f"Color: {name[0] if name else 'Eraser'}"
                            status_timer = 30
                        elif action[0] == "clear":
                            strokes.clear()
                            canvas[:] = 0
                            status_text = "Canvas Cleared!"
                            status_timer = 30
                        elif action[0] == "save":
                            fname = save_drawing(canvas)
                            status_text = f"Saved: {os.path.basename(fname)}"
                            status_timer = 60

                # --- Gesture: Fist / no fingers = PAUSE ---
                else:
                    is_drawing = False
                    current_stroke = None

                # Draw hand landmarks
                draw_hand_landmarks(image, hand_landmarks, w, h)

                # Draw circle at index finger tip
                cv2.circle(image, (finger_x, finger_y), 8, draw_color, -1)

        else:
            is_drawing = False
            current_stroke = None

        # --- Render the drawing canvas ---
        render_canvas(canvas, strokes)

        # --- Blend canvas onto camera feed ---
        gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)

        bg = cv2.bitwise_and(image, image, mask=mask_inv)
        fg = cv2.bitwise_and(canvas, canvas, mask=mask)
        combined = cv2.add(bg, fg)

        # Draw toolbar
        draw_toolbar(combined, draw_color, brush_thickness)

        # Status text
        if status_timer > 0:
            cv2.putText(combined, status_text, (w // 2 - 100, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            status_timer -= 1

        cv2.imshow('Air Draw', combined)

        # --- Keyboard Controls ---
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == ord('+') or key == ord('='):
            brush_thickness = min(brush_thickness + 2, 30)
        elif key == ord('-') or key == ord('_'):
            brush_thickness = max(brush_thickness - 2, 2)
        elif key == ord('c'):
            strokes.clear()
            canvas[:] = 0
            status_text = "Canvas Cleared!"
            status_timer = 30
        elif key == ord('s'):
            fname = save_drawing(canvas)
            status_text = f"Saved: {os.path.basename(fname)}"
            status_timer = 60

cap.release()
cv2.destroyAllWindows()
