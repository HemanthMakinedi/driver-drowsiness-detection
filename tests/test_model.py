import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# Get paths relative to tests/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "drowiness_new7.h5")

def test_model_exists():
    """Verify that the model file is located in the models/ directory."""
    assert os.path.exists(MODEL_PATH), f"Keras model not found at: {MODEL_PATH}"

def test_model_loading_and_shapes():
    """Verify that the Keras model loads correctly and matches expected input/output shapes."""
    # Load model
    model = load_model(MODEL_PATH)
    assert model is not None, "Failed to load Keras model."
    
    # Check input shape: (None, 145, 145, 3)
    input_shape = model.input_shape
    assert input_shape == (None, 145, 145, 3), f"Expected input shape (None, 145, 145, 3), got {input_shape}"
    
    # Check output shape: (None, 4)
    output_shape = model.output_shape
    assert output_shape == (None, 4), f"Expected output shape (None, 4), got {output_shape}"

def test_model_inference():
    """Verify that the Keras model can execute a forward pass on a dummy image tensor."""
    model = load_model(MODEL_PATH)
    
    # Generate a dummy input batch: shape (1, 145, 145, 3)
    dummy_input = np.random.rand(1, 145, 145, 3).astype(np.float32)
    
    # Run prediction
    pred = model.predict(dummy_input, verbose=0)
    
    assert pred.shape == (1, 4), f"Expected prediction shape (1, 4), got {pred.shape}"
    
    # Check softmax sum is close to 1.0
    prob_sum = np.sum(pred[0])
    assert np.isclose(prob_sum, 1.0, atol=1e-5), f"Softmax probabilities sum to {prob_sum}, expected 1.0"


def test_missing_eye_invalidates_its_stale_prediction_and_closed_streak():
    from src.detect_drowsiness import reset_missing_eye_states

    # Right eye disappears: do not carry its previous closed prediction forward.
    assert reset_missing_eye_states(True, False, 2, 2, 12) == (2, 3, 0)
    # Left eye disappears: do not carry its previous closed prediction forward.
    assert reset_missing_eye_states(False, True, 2, 2, 12) == (3, 2, 0)
    # Both eyes visible: preserve current predictions and streak.
    assert reset_missing_eye_states(True, True, 2, 2, 7) == (2, 2, 7)


def test_alarm_worker_exits_when_stop_event_is_set():
    import threading
    from src.detect_drowsiness import beep_alarm_loop

    stop_event = threading.Event()
    stop_event.set()
    worker = threading.Thread(target=beep_alarm_loop, args=(stop_event,))
    worker.start()
    worker.join(timeout=1)
    assert not worker.is_alive()
