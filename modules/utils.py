"""
Small reusable helpers: distance, mapping, FPS counter and a gesture
smoothing / debouncing buffer.
"""

import time
import math
from collections import deque, Counter


def distance(p1, p2):
    """Euclidean distance between two (x, y) points."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def map_range(value, in_min, in_max, out_min, out_max):
    """Linearly map value from one range to another, with clamping."""
    value = max(min(value, in_max), in_min)
    return (value - in_min) * (out_max - out_min) / (in_max - in_min) + out_min


class FPS:
    """Simple exponential-moving-average FPS counter."""

    def __init__(self, smoothing=0.9):
        self.smoothing = smoothing
        self.prev_time = time.time()
        self.fps = 0.0

    def update(self):
        now = time.time()
        dt = now - self.prev_time
        self.prev_time = now
        if dt > 0:
            instant_fps = 1.0 / dt
            self.fps = self.smoothing * self.fps + (1 - self.smoothing) * instant_fps
        return self.fps


class GestureSmoother:
    """
    Keeps a rolling history of recently recognized gestures and returns the
    majority gesture only once it has been stable for `hold_frames` frames.
    This filters out single-frame misclassifications caused by camera noise.
    """

    def __init__(self, history_len=6, hold_frames=4):
        self.history = deque(maxlen=history_len)
        self.hold_frames = hold_frames
        self.stable_gesture = "None"

    def update(self, gesture_name):
        self.history.append(gesture_name)
        if len(self.history) < self.hold_frames:
            return self.stable_gesture

        recent = list(self.history)[-self.hold_frames:]
        most_common, count = Counter(recent).most_common(1)[0]
        if count == self.hold_frames:
            self.stable_gesture = most_common
        return self.stable_gesture


class Cooldown:
    """A simple reusable cooldown/debounce timer for discrete commands."""

    def __init__(self, seconds):
        self.seconds = seconds
        self.last_trigger = 0.0

    def ready(self):
        return (time.time() - self.last_trigger) >= self.seconds

    def trigger(self):
        self.last_trigger = time.time()
