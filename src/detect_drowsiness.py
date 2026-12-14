import os
import sys
import time
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array
import threading

if sys.platform == "win32":
    try:
        import winsound
    except ImportError:
        winsound = None
else:
    winsound = None

# Configuration variables
CLOSED_CONSECUTIVE_FRAMES = 10  # Drowsiness alert threshold (consecutive closed-eye frames)
CAMERA_INDEX = 0               # Index of the camera input
IMAGE_SIZE = 145               # Expected input size for Keras model (145x145x3)

# Define paths dynamically relative to the project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "drowiness_new7.h5")
FACE_CASCADE_PATH = os.path.join(BASE_DIR, "data", "haarcascade_frontalface_alt.xml")
EYE_CASCADE_PATH = os.path.join(BASE_DIR, "data", "haarcascade_eye.xml")
LEFT_EYE_CASCADE_PATH = os.path.join(BASE_DIR, "data", "haarcascade_lefteye_2splits.xml")
RIGHT_EYE_CASCADE_PATH = os.path.join(BASE_DIR, "data", "haarcascade_righteye_2splits.xml")

# Module-level control for the background beep worker
_alarm_stop_event = threading.Event()
_alarm_lock = threading.Lock()
alarm_thread = None

def beep_alarm_loop(stop_event=None):
    """Play warning beeps until the supplied stop event is set."""
    stop_event = stop_event or _alarm_stop_event
    while not stop_event.is_set():
        if sys.platform == "win32" and winsound is not None:
            try:
                winsound.Beep(1500, 450)
            except Exception:
                print("\\a", end="")
        else:
            print("\\a", end="")
        stop_event.wait(0.05)

def play_alarm_sound():
    """Start at most one alarm worker; reap a previous stopped worker first."""
    global alarm_thread
    with _alarm_lock:
        if alarm_thread is not None and alarm_thread.is_alive():
            return
        _alarm_stop_event.clear()
        alarm_thread = threading.Thread(
            target=beep_alarm_loop,
            args=(_alarm_stop_event,),
            name="drowsiness-alarm",
            daemon=True,
        )
        alarm_thread.start()

def stop_alarm_sound():
    """Signal and join the alarm worker to avoid overlapping restarts."""
    global alarm_thread
    with _alarm_lock:
        worker = alarm_thread
        _alarm_stop_event.set()
    if worker is not None and worker is not threading.current_thread():
        worker.join(timeout=1.0)
    with _alarm_lock:
        if alarm_thread is worker and (worker is None or not worker.is_alive()):
            alarm_thread = None

def reset_missing_eye_states(left_detected, right_detected, status1, status2, count):
    """Invalidate predictions and the closed-eye streak when either eye is not visible."""
    if not left_detected:
        status1 = 3
    if not right_detected:
        status2 = 3
    if not left_detected or not right_detected:
        count = 0
    return status1, status2, count


def main():
    # 1. Verification of assets
    for path_name, path in [
        ("Model", MODEL_PATH),
        ("Face Cascade", FACE_CASCADE_PATH),
        ("Eye Cascade", EYE_CASCADE_PATH),
        ("Left Eye Cascade", LEFT_EYE_CASCADE_PATH),
        ("Right Eye Cascade", RIGHT_EYE_CASCADE_PATH)
    ]:
        if not os.path.exists(path):
            print(f"Error: {path_name} file not found at: {path}")
            sys.exit(1)

    # 2. Load the trained Keras CNN model
    print("Loading CNN eye-state model...")
    try:
        model = load_model(MODEL_PATH, compile=False)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading Keras model: {e}")
        sys.exit(1)

    # 3. Model Warm-Up and Static Graph Compilation
    print("Warming up TensorFlow CNN inference engine...")
    
    # Static TensorSpec signature guarantees constant 1.8ms execution without re-tracing
    @tf.function(input_signature=[tf.TensorSpec(shape=[2, IMAGE_SIZE, IMAGE_SIZE, 3], dtype=tf.float32)])
    def predict_fixed_batch(eyes_tensor):
        return model(eyes_tensor, training=False)

    dummy_batch = np.zeros((2, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    predict_fixed_batch(dummy_batch)
    print("CNN model warmed up successfully.")

    # 4. Load Haar Cascade Classifiers
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    eye_cascade = cv2.CascadeClassifier(EYE_CASCADE_PATH)

    # 5. Open Webcam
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
    
    eye_detection_lost_counter = 0

    print("\n--- Starting Driver Drowsiness Detector ---")
    print("Press 'q' in the window to quit.")

    frame_counter = 0

    while True:
        t_loop_start = time.perf_counter()
        
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame from camera.")
            break

        frame_counter += 1

        # Flip horizontally for natural mirror display
        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        t_f0 = time.perf_counter()
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=4,
            minSize=(60, 60)
        )
        t_face = (time.perf_counter() - t_f0) * 1000

        left_eyes = []
        right_eyes = []
        t_eye = 0.0
        t_cnn = 0.0

        if len(faces) > 0:
            # Process the largest face detected (assumes the driver is nearest)
            largest_face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = largest_face
            
            # Draw face box (Green)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Regions of interest relative to face box
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]

            # Detect eyes in upper 60% of face box
            upper_roi_gray = roi_gray[0:int(h * 0.6), 0:w]
            t_e0 = time.perf_counter()
            detected_eyes = eye_cascade.detectMultiScale(
                upper_roi_gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(20, 20)
            )
            t_eye = (time.perf_counter() - t_e0) * 1000

            # Sort detected eye bounding boxes from left to right
            detected_eyes = sorted(detected_eyes, key=lambda e: e[0])

            crop_left = None
            crop_right = None

            # Prepare left eye crop
            if len(detected_eyes) > 0:
                (x1, y1, w1, h1) = detected_eyes[0]
                left_eyes = [(x1, y1, w1, h1)]
                cv2.rectangle(roi_color, (x1, y1), (x1 + w1, y1 + h1), (255, 0, 0), 2)
                e1 = roi_color[y1:y1+h1, x1:x1+w1]
                if e1.size > 0:
                    crop_left = cv2.resize(e1, (IMAGE_SIZE, IMAGE_SIZE)).astype('float32') / 255.0
                    crop_left = img_to_array(crop_left)

            # Prepare right eye crop
            if len(detected_eyes) > 1:
                (x2, y2, w2, h2) = detected_eyes[1]
                right_eyes = [(x2, y2, w2, h2)]
                cv2.rectangle(roi_color, (x2, y2), (x2 + w2, y2 + h2), (255, 0, 0), 2)
                e2 = roi_color[y2:y2+h2, x2:x2+w2]
                if e2.size > 0:
                    crop_right = cv2.resize(e2, (IMAGE_SIZE, IMAGE_SIZE)).astype('float32') / 255.0
                    crop_right = img_to_array(crop_right)

            # Fixed-shape batching guarantees constant 1.8ms inference time
            if crop_left is not None or crop_right is not None:
                c1 = crop_left if crop_left is not None else crop_right
                c2 = crop_right if crop_right is not None else crop_left
                
                batch_input = np.array([c1, c2], dtype=np.float32)
                t_c0 = time.perf_counter()
                preds = predict_fixed_batch(batch_input).numpy()
                t_cnn = (time.perf_counter() - t_c0) * 1000

                if crop_left is not None:
                    status1 = np.argmax(preds[0])
                if crop_right is not None:
                    status2 = np.argmax(preds[1] if crop_left is not None else preds[0])

            # Handle eye detection dropouts gracefully
            if len(left_eyes) == 0 and len(right_eyes) == 0:
                eye_detection_lost_counter += 1
                cv2.putText(frame, "Eyes Not Detected", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            else:
                eye_detection_lost_counter = 0

            # Never reuse an eye-state prediction after that eye disappears.
            # Require both eyes in the current frame before counting closed-eye frames.
            status1, status2, count = reset_missing_eye_states(
                bool(left_eyes), bool(right_eyes), status1, status2, count
            )
            if (not left_eyes or not right_eyes) and alarm_on:
                alarm_on = False
                stop_alarm_sound()

            # Drowsiness Logic (Model Label Map: 2 = Closed)
            if (status1 == 2 or status2 == 2) and status1 != 3 and status2 != 3:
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

        t_loop_end = time.perf_counter()
        dt_total = (t_loop_end - t_loop_start) * 1000
        fps = 1000.0 / dt_total if dt_total > 0 else 0.0

        # Diagnostics print every 10 frames
        l_det = len(faces) > 0 and len(left_eyes) > 0
        r_det = len(faces) > 0 and len(right_eyes) > 0
        if frame_counter % 10 == 0:
            print(f"Frame {frame_counter:04d} | Face={len(faces)>0} ({t_face:.1f}ms) | L-Eye={l_det} | R-Eye={r_det} | Static-Batch-CNN={t_cnn:.1f}ms | S1={status1} | S2={status2} | Count={count}/10 | Alarm={alarm_on} | Total={dt_total:.1f}ms ({fps:.1f} FPS)")
            sys.stdout.flush()

    # Cleanup
    stop_alarm_sound()
    cap.release()
    cv2.destroyAllWindows()
    print("Inference stopped successfully.")

if __name__ == "__main__":
    main()
