"""
GestureRecognizer
------------------
Recognizes a fixed vocabulary of static gestures from a single hand's
21 landmarks + finger-up states, and a few dynamic gestures (swipe,
air-draw motion) from a short history of fingertip positions.

Design notes
------------
This ships with a transparent, dependency-free RULE-BASED engine so the
project runs out of the box with no training step. It is intentionally
structured so it can be swapped for / blended with a trained ML model:
see `modules/ml_classifier.py` and `train_custom_gesture.py`, which use
the exact same feature vector (`landmarks_to_feature_vector`) so a
Random Forest / SVM classifier can be dropped in without touching the
rest of the pipeline.

Each recognized gesture returns a (name, confidence) tuple so the UI can
show a live confidence score.
"""

import math
from collections import deque

from modules.utils import distance


# ----------------------------- Static gestures ------------------------------

def landmarks_to_feature_vector(landmarks):
    """
    Convert 21 (x, y, z) landmarks into a translation/scale-normalized
    feature vector. Used both by the rule engine (for distance checks)
    and by the optional ML classifier, so custom-trained gestures and
    built-in gestures share the same representation.
    """
    wrist = landmarks[0]
    # Scale by the distance wrist -> middle-finger MCP (landmark 9) so the
    # feature vector is roughly invariant to hand size / camera distance.
    scale = distance(wrist, landmarks[9]) or 1.0

    features = []
    for (x, y, z) in landmarks:
        features.append((x - wrist[0]) / scale)
        features.append((y - wrist[1]) / scale)
        features.append(z)
    return features


def classify_static_gesture(landmarks, fingers):
    """
    Rule-based classification of a single hand pose.
    Returns (gesture_name, confidence 0-1).
    """
    thumb, index, middle, ring, pinky = fingers
    total_up = sum(fingers)

    thumb_tip, index_tip, middle_tip = landmarks[4], landmarks[8], landmarks[12]
    pinky_tip = landmarks[20]

    pinch_index_dist = distance(thumb_tip, index_tip)
    pinch_middle_dist = distance(thumb_tip, middle_tip)
    thumb_pinky_dist = distance(thumb_tip, pinky_tip)

    # --- Pinches (used for clicks / continuous control elsewhere) ---
    if pinch_index_dist < 35 and not middle and not ring and not pinky:
        return "Pinch_Index", 0.95

    if pinch_middle_dist < 35 and not index and not ring and not pinky:
        return "Pinch_Middle", 0.9

    # --- Open palm: all 5 fingers extended ---
    if total_up == 5:
        return "Open_Palm", 0.95

    # --- Fist: no fingers extended ---
    if total_up == 0:
        return "Fist", 0.95

    # --- Only index up: pointing / cursor move ---
    if index and not middle and not ring and not pinky and not thumb:
        return "Point_Index", 0.9

    # --- Index + middle up (peace sign / scroll gesture) ---
    if index and middle and not ring and not pinky:
        return "Two_Fingers", 0.85

    # --- Thumb + pinky extended only ("call me" / volume gesture) ---
    if thumb and pinky and not index and not middle and not ring:
        return "Thumb_Pinky", 0.85
        # used for volume control

    # --- Thumb up only ---
    if thumb and not index and not middle and not ring and not pinky:
        return "Thumb_Up", 0.85

    # --- Three fingers (index, middle, ring) up ---
    if index and middle and ring and not pinky and not thumb:
        return "Three_Fingers", 0.8

    return "Unknown", 0.3


# ----------------------------- Dynamic gestures ------------------------------

class DynamicGestureTracker:
    """
    Tracks fingertip trajectory over time to detect motion-based gestures:
    horizontal swipes (next/previous track / window switching) and simple
    air-drawing strokes.
    """

    def __init__(self, history_len=15, swipe_min_dist=120, swipe_max_time=0.6):
        self.positions = deque(maxlen=history_len)
        self.timestamps = deque(maxlen=history_len)
        self.swipe_min_dist = swipe_min_dist
        self.swipe_max_time = swipe_max_time

    def update(self, point, timestamp):
        self.positions.append(point)
        self.timestamps.append(timestamp)

    def detect_swipe(self):
        """Returns 'Swipe_Left', 'Swipe_Right', or None."""
        if len(self.positions) < 2:
            return None

        start = self.positions[0]
        end = self.positions[-1]
        dt = self.timestamps[-1] - self.timestamps[0]

        if dt == 0 or dt > self.swipe_max_time:
            return None

        dx = end[0] - start[0]
        dy = end[1] - start[1]

        if abs(dx) > self.swipe_min_dist and abs(dx) > abs(dy) * 1.5:
            self.positions.clear()
            self.timestamps.clear()
            return "Swipe_Right" if dx > 0 else "Swipe_Left"

        return None

    def reset(self):
        self.positions.clear()
        self.timestamps.clear()


# ----------------------------- Two-hand gestures ------------------------------

def classify_two_hand_gesture(hands_data):
    """
    Very small vocabulary of two-hand gestures based on the distance
    between the two index fingertips, e.g. for zoom control.
    Returns (gesture_name, confidence, extra_value) or (None, 0, None).
    """
    if len(hands_data) < 2:
        return None, 0.0, None

    tip_a = hands_data[0]["landmarks"][8]
    tip_b = hands_data[1]["landmarks"][8]
    d = distance(tip_a, tip_b)

    return "Two_Hand_Span", 0.9, d
