import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
import webbrowser
import time
import os

# --------- SETTINGS ---------
# Always resolve model path relative to this script's location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "emotion_model.h5")

IMG_SIZE = 48
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Color map (BGR format)
EMOTION_COLORS = {
    "happy":   (0, 255, 0),
    "sad":     (255, 100, 0),
    "angry":   (0, 0, 255),
    "surprise":(0, 255, 255),
    "fear":    (0, 165, 255),
    "neutral": (200, 200, 200),
    "disgust": (128, 0, 128)
}

# Spotify search queries
emotion_to_query = {
    "angry":   "rock metal songs",
    "disgust": "chill vibes",
    "fear":    "calm relaxing songs",
    "happy":   "happy upbeat songs",
    "sad":     "sad emotional songs",
    "surprise":"party hits",
    "neutral": "lofi chill beats"
}

# FIX: Labels MUST be alphabetical — flow_from_directory sorts folders A-Z
# WRONG (old): ["angry","disgust","fear","happy","sad","surprise","neutral"]
# CORRECT:      angry=0  disgust=1  fear=2  happy=3  neutral=4  sad=5  surprise=6
emotion_labels = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# --------- LOAD MODEL ---------
try:
    model = load_model(MODEL_PATH)
    print(f"Model loaded from: {MODEL_PATH}")
except Exception as e:
    print(f"Could not load model: {e}")
    print(f"Make sure emotion_model.h5 is in the same folder as this script.")
    model = None

# FIX: Load face cascade ONCE, not on every frame
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# --------- MEDIA PIPE HANDS ---------
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands    = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# --------- STATE VARIABLES ---------
paused            = False
last_emotion      = None
cooldown          = 2
last_trigger_time = 0

# --------- HELPERS ---------
def draw_bg_text(img, text, pos, color=(255,255,255), bg_color=(0,0,0),
                 scale=1, thickness=2, padding=10, font=cv2.FONT_HERSHEY_DUPLEX):
    x, y = pos
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(img, (x-padding, y-h-padding), (x+w+padding, y+padding-5), bg_color, -1)
    cv2.putText(img, text, (x, y-5), font, scale, color, thickness)
    return y - h - 5

def draw_corners(img, bbox, color, thickness=3, corner_length=25):
    x, y, w, h = bbox
    pts = [
        ((x,   y),   (x+corner_length, y)),
        ((x,   y),   (x,   y+corner_length)),
        ((x+w, y),   (x+w-corner_length, y)),
        ((x+w, y),   (x+w, y+corner_length)),
        ((x,   y+h), (x+corner_length, y+h)),
        ((x,   y+h), (x,   y+h-corner_length)),
        ((x+w, y+h), (x+w-corner_length, y+h)),
        ((x+w, y+h), (x+w, y+h-corner_length)),
    ]
    for p1, p2 in pts:
        cv2.line(img, p1, p2, color, thickness)

# --------- CAMERA ---------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("Show your palm to pause/resume or play Spotify. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --------- HAND DETECTION ---------
    results       = hands.process(rgb_frame)
    palm_detected = False
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame, handLms, mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(255,255,0), thickness=2, circle_radius=3),
                mp_draw.DrawingSpec(color=(255,255,0), thickness=2, circle_radius=3)
            )
            palm_detected = True

    # --------- EMOTION DETECTION ---------
    current_emotion = None
    if model and not paused:
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
            face_roi = face_roi.reshape(1, IMG_SIZE, IMG_SIZE, 1) / 255.0

            pred            = model.predict(face_roi, verbose=0)[0]
            idx             = np.argmax(pred)
            confidence      = pred[idx]
            current_emotion = emotion_labels[idx]  # FIX: correct label order
            emotion_color   = EMOTION_COLORS.get(current_emotion, (255,255,255))

            draw_corners(frame, (x, y, w, h), emotion_color, thickness=3, corner_length=25)

            cv2.rectangle(frame, (x, y-25), (x+w, y-5), (0,0,0), -1)
            cv2.rectangle(frame, (x, y-25), (x+int(w*confidence), y-5), emotion_color, -1)

            label = f"{current_emotion.upper()} ({confidence*100:.1f}%)"
            cv2.putText(frame, label, (x+5, y-10),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (255,255,255), 1)

    # --------- PALM LOGIC ---------
    current_time  = time.time()
    trigger_ready = current_time - last_trigger_time > cooldown

    if palm_detected and trigger_ready:
        flash_color = (0,255,0) if not paused else (0,0,255)
        flash_text  = "PAUSE & PLAY MUSIC" if not paused else "RESUMING DETECTION"

        if int(current_time * 5) % 2 == 0:
            draw_bg_text(frame, flash_text,
                         (width//2 - 250, height - 50),
                         flash_color, (0,0,0), 1.8, 3, padding=15)

        last_trigger_time = current_time
        if not paused:
            paused = True
            if current_emotion:
                query = emotion_to_query[current_emotion]
                print(f"Playing Spotify for emotion: {current_emotion}")
                webbrowser.open(f"https://open.spotify.com/search/{query}")
                last_emotion = current_emotion
        else:
            paused = False
            print(f"Resumed detection. Last emotion: {last_emotion}")

    # --------- STATUS BAR ---------
    if paused:
        state_text  = f"PAUSED | LAST MOOD: {last_emotion.upper() if last_emotion else 'NONE'}"
        state_color = (0, 0, 255)
    else:
        state_text  = "LIVE MOOD DJ ACTIVE"
        state_color = (0, 255, 0)

    (tw, th), _ = cv2.getTextSize(state_text, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)
    draw_bg_text(frame, state_text, (width//2 - tw//2, 35), state_color, (0,0,0), 0.8, 2, padding=10)

    # --------- COOLDOWN BAR ---------
    cooldown_ratio = min((current_time - last_trigger_time) / cooldown, 1.0)
    bx, by, bw, bh = 10, 80, 120, 10
    cv2.putText(frame, f"Trigger Ready: {cooldown_ratio*100:.0f}%",
                (bx, by-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
    cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (50,50,50), -1)
    cv2.rectangle(frame, (bx, by), (bx+int(bw*cooldown_ratio), by+bh), (0,255,0), -1)

    cv2.imshow("Mood Music DJ", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()