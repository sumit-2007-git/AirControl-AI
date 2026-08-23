"""
MLGestureClassifier
--------------------
Optional layer that loads a scikit-learn model (trained via
`train_custom_gesture.py`) and predicts a gesture label + confidence
from the same normalized feature vector used by the rule-based engine
(see `gesture_recognizer.landmarks_to_feature_vector`).

If no trained model file is present, `is_available()` returns False and
`main.py` simply keeps using the built-in rule-based gestures. This lets
users add fully custom, personalized gestures without touching any of
the core recognition code.
"""

import os
import joblib
import numpy as np

MODEL_PATH = os.path.join("models", "custom_gesture_model.pkl")
LABELS_PATH = os.path.join("models", "custom_gesture_labels.pkl")


class MLGestureClassifier:
    def __init__(self, model_path=MODEL_PATH, labels_path=LABELS_PATH):
        self.model = None
        self.labels = None
        if os.path.exists(model_path) and os.path.exists(labels_path):
            try:
                self.model = joblib.load(model_path)
                self.labels = joblib.load(labels_path)
            except Exception as e:
                print(f"[MLGestureClassifier] Failed to load model: {e}")

    def is_available(self):
        return self.model is not None

    def predict(self, feature_vector):
        """Returns (label, confidence) or (None, 0.0) if unavailable/unknown."""
        if not self.is_available():
            return None, 0.0

        X = np.array(feature_vector).reshape(1, -1)
        try:
            proba = self.model.predict_proba(X)[0]
            best_idx = int(np.argmax(proba))
            confidence = float(proba[best_idx])
            label = self.labels[best_idx] if self.labels is not None else str(best_idx)
            return label, confidence
        except Exception as e:
            print(f"[MLGestureClassifier] Prediction failed: {e}")
            return None, 0.0
