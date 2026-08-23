"""
HandTracker
-----------
Wraps MediaPipe's modern "Tasks" HandLandmarker API (the legacy
`mp.solutions.hands` API was removed from MediaPipe starting with the
versions that support Python 3.13+, so this project uses the supported
replacement instead).

On first run this automatically downloads the small hand_landmarker.task
model file (a few MB) into the local `models/` folder - after that it
works fully offline.

Provides the same external interface the rest of the project expects:
  - find_hands(frame, draw=True)  -> annotated frame
  - get_hands_data(frame)         -> list of per-hand landmark dicts
  - fingers_up(landmarks, label)  -> [thumb, index, middle, ring, pinky]
"""

import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import config

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# 21-point hand connections (same topology MediaPipe's legacy drawing used)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm base
]


def _ensure_model_downloaded():
    if os.path.exists(MODEL_PATH):
        return
    os.makedirs(MODEL_DIR, exist_ok=True)
    print("[HandTracker] Downloading hand-landmark model (one-time, ~10 MB)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[HandTracker] Model downloaded to", MODEL_PATH)
    except Exception as e:
        raise RuntimeError(
            "Could not download the MediaPipe hand_landmarker.task model. "
            "Check your internet connection, or manually download it from:\n"
            f"{MODEL_URL}\nand place it at: {MODEL_PATH}\n"
            f"Original error: {e}"
        )


class HandTracker:
    # Landmark indices for fingertips and their corresponding lower joints
    TIP_IDS = [4, 8, 12, 16, 20]        # thumb, index, middle, ring, pinky
    PIP_IDS = [3, 6, 10, 14, 18]        # joint just below each tip

    def __init__(self,
                 max_hands=config.MAX_NUM_HANDS,
                 detection_confidence=config.DETECTION_CONFIDENCE,
                 tracking_confidence=config.TRACKING_CONFIDENCE):
        _ensure_model_downloaded()

        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._start_time = time.time()
        self.last_result = None

    def find_hands(self, frame, draw=True):
        """Run detection on a BGR frame and optionally draw landmarks."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - self._start_time) * 1000)

        self.last_result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if draw and self.last_result and self.last_result.hand_landmarks:
            h, w = frame.shape[:2]
            for hand_landmarks in self.last_result.hand_landmarks:
                pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame, pts[a], pts[b], (0, 200, 0), 2)
                for (px, py) in pts:
                    cv2.circle(frame, (px, py), 4, (0, 255, 255), -1)

        return frame

    def get_hands_data(self, frame):
        """
        Returns a list of dicts, one per detected hand:
            {
                "landmarks": [(x_px, y_px, z), ...]   # 21 points
                "label": "Left" | "Right"
                "bbox": (xmin, ymin, xmax, ymax)
            }
        """
        h, w = frame.shape[:2]
        hands_data = []

        result = self.last_result
        if not result or not result.hand_landmarks:
            return hands_data

        for idx, hand_landmarks in enumerate(result.hand_landmarks):
            landmarks = []
            xs, ys = [], []
            for lm in hand_landmarks:
                px, py = int(lm.x * w), int(lm.y * h)
                landmarks.append((px, py, lm.z))
                xs.append(px)
                ys.append(py)

            label = "Right"
            if result.handedness and idx < len(result.handedness):
                label = result.handedness[idx][0].category_name

            bbox = (min(xs), min(ys), max(xs), max(ys))
            hands_data.append({
                "landmarks": landmarks,
                "label": label,
                "bbox": bbox,
            })

        return hands_data

    def fingers_up(self, landmarks, hand_label="Right"):
        """
        Returns a list of 5 booleans [thumb, index, middle, ring, pinky]
        indicating whether each finger is extended ("up").
        """
        fingers = []

        # Thumb: compare x-coordinates (handles mirrored image direction)
        if hand_label == "Right":
            fingers.append(landmarks[self.TIP_IDS[0]][0] > landmarks[self.PIP_IDS[0]][0])
        else:
            fingers.append(landmarks[self.TIP_IDS[0]][0] < landmarks[self.PIP_IDS[0]][0])

        # Other four fingers: tip above pip joint (smaller y = higher on screen)
        for tip_id, pip_id in zip(self.TIP_IDS[1:], self.PIP_IDS[1:]):
            fingers.append(landmarks[tip_id][1] < landmarks[pip_id][1])

        return fingers

    def close(self):
        self.landmarker.close()
