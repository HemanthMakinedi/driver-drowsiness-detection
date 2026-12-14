# Driver Drowsiness Detection System

A real-time computer vision and deep learning system that monitors a driver's face and eyes via webcam to detect signs of drowsiness and alert them.

## Problem Statement
Drowsy driving is a major cause of road accidents worldwide. A system that can automatically monitor a driver's face and trigger an alert if they fall asleep for more than a few seconds can prevent collisions and save lives.

## Project Objectives
1. Perform real-time face and eye tracking from a standard video/webcam feed.
2. Crop and preprocess eye regions for classification.
3. Classify eye state (Open vs. Closed) using a pre-trained Convolutional Neural Network (CNN).
4. Implement a temporal closed-eye counter (consecutive frame logic) to determine if a driver is asleep.
5. Trigger warning overlays and an audible alarm sound when drowsiness is detected, with robust recovery logic.

---

## Architecture & Workflow

```text
       Webcam Video Frame (Live Stream)
                      │
                      ▼
            OpenCV Face Detection
        (Frontal Face Haar Cascade)
                      │
                      ▼
             Eye Region Detection
         (Generic Eye Haar Cascade)
                      │
                      ▼
         Pre-processing (Resize, Normalize)
     (Crop to 145x145x3, Scale pixels [0-1])
                      │
                      ▼
        Keras Convolutional Neural Network
      (4-Class Classification Model)
                      │
                      ▼
         Eye State Determination
        (Index 2 = Closed, 3 = Open)
                      │
                      ▼
       Closed-Eye Frame Counter
    (Warning threshold: 10; counter decays when eyes reopen)
                      │
                      ▼
       Drowsiness Warning & Audible Alarm
          (On-Screen Text & Asynchronous Beep Warning)
```

---

## Technologies Used
* **Python**: Core programming language.
* **OpenCV**: Face/eye tracking and webcam frame manipulation.
* **TensorFlow / Keras**: Deep learning framework used to load and run inference on the CNN model.
* **winsound (Python Standard Library)**: Native Windows audio API used to play non-blocking warning alarm beeps in a background thread.
* **Pytest**: Unit testing framework.

---

## Project Structure

```text
driver-drowsiness-detection/
├── .gitignore
├── requirements.txt
├── README.md
├── LICENSE
├── data/
│   ├── haarcascade_frontalface_alt.xml       # Face cascade loaded by the script
│   ├── haarcascade_eye.xml                   # Eye cascade loaded by the script
│   ├── haarcascade_frontalface_default.xml   # Additional face cascade asset
│   ├── haarcascade_lefteye_2splits.xml       # Required asset checked at startup
│   └── haarcascade_righteye_2splits.xml      # Required asset checked at startup
├── models/
│   └── drowiness_new7.h5                     # Trained Keras CNN model weights
├── src/
│   ├── __init__.py
│   └── detect_drowsiness.py                  # Live webcam inference & alert script
├── notebook/
│   └── driver-drowsiness_notebook.ipynb      # Model training notebook
└── tests/
    ├── __init__.py
    └── test_model.py                         # Pytest unit tests for the Keras model
```

---

## Model Architecture
The pre-trained CNN model (`drowiness_new7.h5`) classifies the crop into 4 classes:
* **Class 0**: yawn
* **Class 1**: no_yawn
* **Class 2**: Closed
* **Class 3**: Open

The neural network is structured as follows:
1. **Conv2D** (256 filters, 3x3 kernel, ReLU activation) + **MaxPooling2D** (2x2)
2. **Conv2D** (128 filters, 3x3 kernel, ReLU activation) + **MaxPooling2D** (2x2)
3. **Conv2D** (64 filters, 3x3 kernel, ReLU activation) + **MaxPooling2D** (2x2)
4. **Conv2D** (32 filters, 3x3 kernel, ReLU activation) + **MaxPooling2D** (2x2)
5. **Flatten** + **Dropout** (0.5)
6. **Dense** (64 units, ReLU activation)
7. **Dense** (4 units, Softmax activation)

---

## Configuration
Important configuration parameters can be found at the top of `src/detect_drowsiness.py`:
```python
CLOSED_CONSECUTIVE_FRAMES = 10  # Counter threshold for triggering the alarm
CAMERA_INDEX = 0               # Index of the camera input device
IMAGE_SIZE = 145               # Expected input dimensions for model
```

---

## Installation & Setup

1. **Navigate to the Project Directory**:
   ```bash
   cd driver-drowsiness-detection
   ```

2. **Install Dependencies**:
   Ensure you have Python 3.10+ installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run

1. **Start Detection**:
   Run the detection script from the repository root:
   ```bash
   python src/detect_drowsiness.py
   ```
2. **Alert Trigger**:
   * When the eye-state logic accumulates a closed-eye counter of 10, a red alert banner "DROWSINESS ALERT!!! WAKE UP!" is drawn and a warning beep plays in a background thread.
   * When the eye-state condition is no longer met, the counter decreases by one per processed frame. The alarm stops when the counter reaches zero; it does not necessarily stop on the first frame where eyes are detected as open.
3. **To Quit**:
   Press **'q'** in the video feed window to stop the webcam feed and exit.

---

## Running Unit Tests
To run the automated test suite and verify that the model file exists, loads with the expected input/output shapes, and produces a valid-shaped prediction on a dummy input:
```bash
python -m pytest
```

---

## Robustness Features
* **Face Dropout Handling**: If no face is detected, the counter is reset to zero and the alarm is silenced instantly to avoid stuck alert states.
* **Eye Detection Feedback**: If a face is detected but neither eye is found, the UI displays an "Eyes Not Detected" message. The script resets both eye-state predictions to the Open class, clears the closed-eye counter, and stops an active alarm immediately. It does not reuse stale eye predictions while both eyes are missing. The left/right eye cascade files are checked for existence at startup, while the generic `haarcascade_eye.xml` classifier is the one loaded for eye detection.
* **Non-blocking Audio**: Plays a warning beep on a background thread utilizing native system call interfaces (e.g. `winsound` on Windows), eliminating sluggish video frames.

---

## Limitations & Future Improvements
* **Cascade Vulnerability**: Haar cascades struggle in low-light environments, with glasses, or when the head is significantly tilted.
* **Future Improvement**: Replace Haar cascades with a more robust facial landmark detector (e.g., MediaPipe or a lightweight facial keypoint detector) for steadier eye cropping.

## Academic Details & Publication

This repository represents the refined codebase developed as a **B.Tech Team Project** focused on driver safety monitoring.

### Research Publication
This project is associated with the academic research paper published in the International Research Journal of Engineering and Technology (IRJET):
* **Paper Title**: `Driver Drowsiness Detection using Deep Learning`
* **Journal**: International Research Journal of Engineering and Technology (IRJET)
* **Volume & Issue**: Volume 10, Issue 12, December 2023
* **Focus**: Real-time driver vigilance verification using CNN classification of eye regions.

---

## License & Attribution

This project is licensed under the **MIT License**. For full terms, please see the [LICENSE](LICENSE) file.

### Base Code Acknowledgement
This project builds upon the original open-source base implementation by **Satyam Singh**:
* **Original Repository**: [satyamgeek/driver_drowsiness_system_CNN](https://github.com/satyamgeek/driver_drowsiness_system_CNN)
* **Original Copyright**: Copyright (c) 2022 Satyam Singh

### Refactoring & Optimization Contributions
The team cleaned, debugged, and optimized the base repository for academic submission, delivering the following improvements:
* **Structure Organization**: Reorganized flat scripts and loose Haar Cascade XMLs into structured directories (`src/`, `data/`, `models/`, `tests/`).
* **dropout Fail-safes**: Resolved critical face and eye detection dropouts that previously caused the alert loop to freeze or trigger false alarms.
* **Audio Refactoring**: Replaced the original unverified MP3 files and external dependency crashes with a native, non-blocking background beep thread (`winsound` on Windows / system beep on Linux) that does not bottleneck camera framerates.
* **Automated Testing**: Added pytest checks for model-file presence, model loading, expected input/output shapes, and a dummy-input forward pass. These tests do not measure real-world webcam detection accuracy.
