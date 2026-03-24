import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
import webbrowser
import time

# --------- SETTINGS ---------
MODEL_PATH = "emotion_model.h5"
IMG_SIZE = 48

# Spotify search queries
emotion_to_query = {
    "angry": "rock metal songs",
    "disgust": "chill vibes",
    "fear": "calm relaxing songs",
    "happy": "happy upbeat songs",
    "sad": "sad emotional songs",
    "surprise": "party hits",
    "neutral": "lofi chill beats"
}

# Mapping index to emotion (make sure it matches your training classes order)
emotion_labels = ["angry","disgust","fear","happy","sad","surprise","neutral"]

# --------- LOAD MODEL ---------
model = load_model(MODEL_PATH)

# --------- MEDIA PIPE HANDS ---------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# --------- STATE VARIABLES ---------
paused = False           # True if detection paused
last_emotion = None
cooldown = 2             # seconds to prevent multiple redirects
last_trigger_time = 0

# --------- CAMERA ---------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("Show your palm to pause/resume or play Spotify. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # mirror
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --------- HAND DETECTION ---------
    results = hands.process(rgb_frame)
    palm_detected = False
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            palm_detected = True

    # --------- EMOTION DETECTION ---------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    current_emotion = None
    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
        face = face.reshape(1, IMG_SIZE, IMG_SIZE, 1)/255.0
        pred = model.predict(face)
        idx = np.argmax(pred)
        current_emotion = emotion_labels[idx]

        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)
        cv2.putText(frame, current_emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    # --------- PALM LOGIC ---------
    current_time = time.time()
    if palm_detected and current_time - last_trigger_time > cooldown:
        last_trigger_time = current_time
        if not paused:
            # Pause detection and play song
            paused = True
            if current_emotion:
                query = emotion_to_query[current_emotion]
                print(f"Playing Spotify for emotion: {current_emotion}")
                webbrowser.open(f"https://open.spotify.com/search/{query}")
                last_emotion = current_emotion
        else:
            # Resume detection (do not redirect)
            paused = False
            print(f"Resumed detection. Last emotion: {last_emotion}")

    # Show state
    state_text = "Paused" if paused else "Detecting"
    cv2.putText(frame, f"State: {state_text}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255),2)

    cv2.imshow("Mood Music DJ", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
