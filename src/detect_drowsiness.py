import os
import sys
import cv2
import numpy as np
import ctypes
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array

# Configuration variables
CLOSED_CONSECUTIVE_FRAMES = 10  # Drowsiness alert threshold (consecutive closed-eye frames)
CAMERA_INDEX = 0               # Index of the camera input
IMAGE_SIZE = 145               # Expected input size for Keras model (145x145x3)

import threading
import time

# Define paths dynamically relative to the project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "drowiness_new7.h5")
FACE_CASCADE_PATH = os.path.join(BASE_DIR, "data", "haarcascade_frontalface_default.xml")
LEFT_EYE_CASCADE_PATH = os.path.join(BASE_DIR, "data", "haarcascade_lefteye_2splits.xml")
RIGHT_EYE_CASCADE_PATH = os.path.join(BASE_DIR, "data", "haarcascade_righteye_2splits.xml")

# Module-level control for background beep thread
alarm_active = False
alarm_thread = None

def beep_alarm_loop():
    """Background thread loop that plays beeps as long as alarm_active is True."""
    global alarm_active
    while alarm_active:
        if sys.platform == "win32":
            try:
                import winsound
                # Beep at 1500 Hz for 450ms
                winsound.Beep(1500, 450)
            except Exception:
                print("\a", end="")
        else:
            # Cross-platform / Linux fallback beep
            print("\a", end="")
        # Minimal pause between beeps
        time.sleep(0.05)

def play_alarm_sound():
    """Start the alarm beep loop in a background thread if not already active."""
    global alarm_active, alarm_thread
    if not alarm_active:
        alarm_active = True
        alarm_thread = threading.Thread(target=beep_alarm_loop)
        alarm_thread.daemon = True
        alarm_thread.start()

def stop_alarm_sound():
    """Stop the alarm beep loop thread."""
    global alarm_active
    alarm_active = False

def main():
    # 1. Verification of assets
    for path_name, path in [
        ("Model", MODEL_PATH),
        ("Face Cascade", FACE_CASCADE_PATH),
        ("Left Eye Cascade", LEFT_EYE_CASCADE_PATH),
        ("Right Eye Cascade", RIGHT_EYE_CASCADE_PATH)
    ]:
        if not os.path.exists(path):
            print(f"Error: {path_name} file not found at: {path}")
            sys.exit(1)

    # 2. Load the trained Keras CNN model
    print("Loading CNN eye-state model...")
    try:
        model = load_model(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading Keras model: {e}")
        sys.exit(1)

    # 3. Load Haar Cascade Classifiers
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    left_eye_cascade = cv2.CascadeClassifier(LEFT_EYE_CASCADE_PATH)
    right_eye_cascade = cv2.CascadeClassifier(RIGHT_EYE_CASCADE_PATH)

    # 4. Open Webcam
    print(f"Accessing webcam (index {CAMERA_INDEX})...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"Error: Could not open camera at index {CAMERA_INDEX}.")
        sys.exit(1)

    # State variables
    count = 0
    alarm_on = False
    status1 = 3  # Start with assumed Open class (3)
    status2 = 3  # Start with assumed Open class (3)
    
    # Counter to track how many frames we have lost eye detection
    eye_detection_lost_counter = 0

    print("\n--- Starting Driver Drowsiness Detector ---")
    print("Press 'q' in the window to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame from camera.")
            break

        # Flip horizontally for natural mirror display
        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) > 0:
            # Process the largest face detected (assumes the driver is nearest)
            largest_face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = largest_face
            
            # Draw face box (Green)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Regions of interest relative to face box
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]

            # Detect left and right eyes
            left_eyes = left_eye_cascade.detectMultiScale(roi_gray)
            right_eyes = right_eye_cascade.detectMultiScale(roi_gray)

            # Flags to track if we updated eye classifications in this frame
            left_eye_updated = False
            right_eye_updated = False

            # Process left eye
            for (x1, y1, w1, h1) in left_eyes:
                cv2.rectangle(roi_color, (x1, y1), (x1 + w1, y1 + h1), (255, 0, 0), 2)
                eye1 = roi_color[y1:y1+h1, x1:x1+w1]
                if eye1.size > 0:
                    eye1 = cv2.resize(eye1, (IMAGE_SIZE, IMAGE_SIZE))
                    eye1 = eye1.astype('float32') / 255.0
                    eye1 = img_to_array(eye1)
                    eye1 = np.expand_dims(eye1, axis=0)
                    
                    # Inference
                    pred1 = model.predict(eye1, verbose=0)
                    status1 = np.argmax(pred1)  # Mapping: 2 = Closed, 3 = Open
                    left_eye_updated = True
                break  # Process only the first detected left eye

            # Process right eye
            for (x2, y2, w2, h2) in right_eyes:
                cv2.rectangle(roi_color, (x2, y2), (x2 + w2, y2 + h2), (255, 0, 0), 2)
                eye2 = roi_color[y2:y2 + h2, x2:x2 + w2]
                if eye2.size > 0:
                    eye2 = cv2.resize(eye2, (IMAGE_SIZE, IMAGE_SIZE))
                    eye2 = eye2.astype('float32') / 255.0
                    eye2 = img_to_array(eye2)
                    eye2 = np.expand_dims(eye2, axis=0)
                    
                    # Inference
                    pred2 = model.predict(eye2, verbose=0)
                    status2 = np.argmax(pred2)  # Mapping: 2 = Closed, 3 = Open
                    right_eye_updated = True
                break  # Process only the first detected right eye

            # Handle eye detection dropouts gracefully
            if not left_eye_updated and not right_eye_updated:
                eye_detection_lost_counter += 1
                cv2.putText(frame, "Eyes Not Detected", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                # If eye detection is lost for more than 5 consecutive frames, reset eye state to Open
                # to prevent stuck alert states due to camera angle shifts or lighting changes.
                if eye_detection_lost_counter > 5:
                    status1 = 3
                    status2 = 3
            else:
                eye_detection_lost_counter = 0

            # Drowsiness Logic (Model Label Map: 2 = Closed)
            if status1 == 2 and status2 == 2:
                count += 1
                status_text = f"Eyes Closed | Closed Frames: {count}/{CLOSED_CONSECUTIVE_FRAMES}"
                cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                # Trigger alert if consecutive closed-eye duration threshold is met
                if count >= CLOSED_CONSECUTIVE_FRAMES:
                    # Draw Red Warning Overlay
                    cv2.rectangle(frame, (10, height - 80), (width - 10, height - 10), (0, 0, 255), -1)
                    cv2.putText(frame, "DROWSINESS ALERT!!! WAKE UP!", (30, height - 40), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
                    
                    if not alarm_on:
                        alarm_on = True
                        play_alarm_sound()
            else:
                cv2.putText(frame, "Eyes Open", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                count = max(0, count - 1)  # Smooth decay of counter rather than instant reset
                if count == 0 and alarm_on:
                    alarm_on = False
                    stop_alarm_sound()

        else:
            # Face detection dropout: reset counter and stop alarm immediately
            count = 0
            if alarm_on:
                alarm_on = False
                stop_alarm_sound()
            cv2.putText(frame, "No Face Detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Show live feed
        cv2.imshow("Drowsiness Detector System", frame)

        # Listen for quit key ('q')
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    stop_alarm_sound()
    cap.release()
    cv2.destroyAllWindows()
    print("Inference stopped successfully.")

if __name__ == "__main__":
    main()
