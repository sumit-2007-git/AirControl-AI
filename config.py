"""
AirControl AI - Global Configuration
--------------------------------------
Central place for all tunable constants used across modules.
Adjust these values to fit your webcam, screen and personal gesture speed.
"""

# ----------------------------- Camera Settings -----------------------------
CAM_INDEX = 0
CAM_WIDTH = 1280
CAM_HEIGHT = 720
FLIP_CAMERA = True                 # mirror the image so movement feels natural

# ----------------------------- MediaPipe Hands -----------------------------
MAX_NUM_HANDS = 2
DETECTION_CONFIDENCE = 0.75
TRACKING_CONFIDENCE = 0.7

# ----------------------------- Mouse Control -------------------------------
# The webcam frame is mapped to the screen using a smaller active "frame
# reduction" box so the user doesn't have to reach the physical edges.
FRAME_REDUCTION = 100
SMOOTHENING = 5                    # higher = smoother but more lag
CLICK_COOLDOWN = 0.35               # seconds between accepted clicks
DOUBLE_CLICK_WINDOW = 0.4           # seconds between two pinches -> double click

# ----------------------------- Gesture Thresholds ---------------------------
PINCH_THRESHOLD = 35                # px distance (in frame) to count as a pinch
FINGER_UP_ANGLE_THRESHOLD = 0.6     # relative bend threshold for "finger up"

# Distance range used to map continuous gestures (volume / brightness / zoom)
DIST_MIN = 20
DIST_MAX = 200

# ----------------------------- Gesture Smoothing ----------------------------
GESTURE_HISTORY_LEN = 6             # frames used for majority-vote smoothing
GESTURE_HOLD_FRAMES = 4             # frames a gesture must persist to trigger

# ----------------------------- Command Cooldowns ----------------------------
COMMAND_COOLDOWN = 0.8              # generic cooldown for discrete commands
SCREENSHOT_DIR = "screenshots"

# ----------------------------- Misc -----------------------------------------
SHOW_FPS = True
SHOW_LANDMARKS = True
WINDOW_NAME = "AirControl AI"

# Set True to print every keypress detected by the video window to the
# terminal. Useful for diagnosing "pressing 'd' does nothing" type issues -
# if nothing prints when you press a key, the video window doesn't have
# keyboard focus (click on it first) or your OpenCV build has a GUI issue.
DEBUG_KEYS = True
