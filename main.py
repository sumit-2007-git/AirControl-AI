"""
AirControl AI - Main Application
==================================
Real-time touchless computer control using hand gestures.

Run:
    python main.py

Controls implemented (mapped from AirControl_AI_Hand_Gesture_Project_Features.pdf):
  - Point with index finger only         -> move mouse cursor
  - Pinch thumb+index                    -> left click / drag (hold) / double click
  - Pinch thumb+middle                   -> right click
  - Index+middle fingers up, move Y      -> scroll up/down
  - Thumb+pinky extended, move hand up/down (right hand)  -> volume control
  - Thumb+pinky extended, move hand up/down (left hand)   -> brightness control
  - Open palm (held)                     -> play / pause media
  - Fist (held)                          -> screenshot
  - Fast horizontal swipe (index point)  -> next / previous track
  - Three fingers up + swipe             -> next / previous presentation slide
  - Two hands, index tips spread apart   -> zoom in
  - Two hands, index tips brought close  -> zoom out
  - 'w' key                              -> switch window (alt+tab) [keyboard demo hook]
  - 'd' key                              -> toggle Air Drawing mode
  - 'f' key                              -> toggle fullscreen
  - 'q' key                              -> quit

Press 'h' while running to toggle the on-screen help overlay.

--------------------------- Air Drawing mode ---------------------------
Press 'd' to enter/exit Air Drawing mode. While active, normal mouse/
system control gestures are suspended and instead:
  - Point_Index (index finger only)      -> pen down, draws a stroke
  - Any other gesture / no hand          -> pen up (stroke ends)
  - Pinch thumb+index                    -> eraser (big soft eraser)
  - Fist (held)                          -> clear the canvas
  - Number keys 1-5                      -> pick a color
  - '+' / '-'                            -> increase / decrease brush size
  - 's'                                  -> save the drawing as a PNG
--------------------------------------------------------------------------
"""

import time
import sys

import cv2

import config
from modules.hand_tracker import HandTracker
from modules.gesture_recognizer import (
    classify_static_gesture,
    classify_two_hand_gesture,
    landmarks_to_feature_vector,
    DynamicGestureTracker,
)
from modules.ml_classifier import MLGestureClassifier
from modules.air_draw import AirCanvas
from modules.controllers import (
    MouseController,
    VolumeController,
    BrightnessController,
    MediaController,
    SystemController,
)
from modules.utils import FPS, GestureSmoother, Cooldown, distance, map_range


class GestureCommandHistory:
    """Feature #30 support: records recognized gestures with timestamps."""

    def __init__(self, max_len=200):
        self.entries = []
        self.max_len = max_len

    def log(self, gesture_name, extra=""):
        ts = time.strftime("%H:%M:%S")
        self.entries.append((ts, gesture_name, extra))
        if len(self.entries) > self.max_len:
            self.entries.pop(0)

    def recent(self, n=5):
        return self.entries[-n:]


def draw_hud(frame, fps, gesture_name, confidence, volume_pct, brightness_pct, history):
    h, w = frame.shape[:2]
    overlay_h = 130
    cv2.rectangle(frame, (0, 0), (w, overlay_h), (20, 20, 20), -1)

    if config.SHOW_FPS:
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(frame, f"Gesture: {gesture_name}", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
    cv2.putText(frame, f"Confidence: {confidence*100:.1f}%", (10, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)

    cv2.putText(frame, f"Vol: {volume_pct}%  Bright: {brightness_pct}%",
                (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)

    # last few history entries, right-aligned
    y = 25
    for ts, name, extra in reversed(history.recent(4)):
        text = f"{ts}  {name} {extra}"
        cv2.putText(frame, text, (w - 340, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (200, 200, 200), 1)
        y += 22


def main():
    cap = cv2.VideoCapture(config.CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAM_HEIGHT)

    if not cap.isOpened():
        print("ERROR: Could not open webcam. Check CAM_INDEX in config.py.")
        sys.exit(1)

    tracker = HandTracker()
    mouse = MouseController()
    volume_ctrl = VolumeController()
    brightness_ctrl = BrightnessController()
    media_ctrl = MediaController()
    system_ctrl = SystemController()
    ml_classifier = MLGestureClassifier()

    fps_counter = FPS()
    smoother = GestureSmoother(config.GESTURE_HISTORY_LEN, config.GESTURE_HOLD_FRAMES)
    swipe_tracker = DynamicGestureTracker()
    history = GestureCommandHistory()

    click_cd = Cooldown(config.CLICK_COOLDOWN)
    action_cd = Cooldown(config.COMMAND_COOLDOWN)
    zoom_cd = Cooldown(config.COMMAND_COOLDOWN)
    play_pause_cd = Cooldown(1.2)
    screenshot_cd = Cooldown(1.5)

    volume_pct, brightness_pct = 50, 50
    last_gesture_name, last_confidence = "None", 0.0
    show_help = True
    is_fullscreen = False
    air_draw_mode = False
    air_canvas = None
    clear_canvas_cd = Cooldown(1.5)

    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(config.WINDOW_NAME, 1280, 720)
    cv2.startWindowThread()  # helps the window pump/receive keyboard events reliably

    # Try to force the video window into focus on startup. This is the #1
    # cause of "I pressed 'd' and nothing happened" - on Windows/Linux the
    # terminal often keeps keyboard focus instead of the OpenCV window.
    try:
        cv2.setWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
        cv2.waitKey(1)
        cv2.setWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_TOPMOST, 0)
    except cv2.error:
        pass  # not all OpenCV builds support WND_PROP_TOPMOST - safe to ignore

    print("[Info] If 'd' / other keys don't seem to work, click the video")
    print("       window once to give it keyboard focus, then try again.")

    if ml_classifier.is_available():
        print("[Info] Custom trained gesture model detected and loaded.")
    else:
        print("[Info] No custom model found - using built-in rule-based gestures.")
        print("       (Run train_custom_gesture.py to add your own gestures.)")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if config.FLIP_CAMERA:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        if air_canvas is None:
            air_canvas = AirCanvas(w, h)

        frame = tracker.find_hands(frame, draw=config.SHOW_LANDMARKS)
        hands_data = tracker.get_hands_data(frame)

        gesture_name, confidence = "None", 0.0

        # =====================================================================
        # AIR DRAWING MODE - takes over all gesture handling while active
        # =====================================================================
        if air_draw_mode:
            if len(hands_data) == 1:
                hand = hands_data[0]
                landmarks = hand["landmarks"]
                label = hand["label"]
                fingers = tracker.fingers_up(landmarks, label)
                gesture_name, confidence = classify_static_gesture(landmarks, fingers)
                stable_gesture = smoother.update(gesture_name)
                index_tip = landmarks[8]

                if stable_gesture == "Point_Index":
                    air_canvas.draw_point(index_tip, erase=False)
                elif stable_gesture == "Pinch_Index":
                    air_canvas.draw_point(index_tip, erase=True)
                elif stable_gesture == "Fist":
                    if clear_canvas_cd.ready():
                        air_canvas.clear()
                        history.log("Canvas_Cleared")
                        clear_canvas_cd.trigger()
                    air_canvas.lift_pen()
                else:
                    air_canvas.lift_pen()

                last_gesture_name, last_confidence = stable_gesture, confidence
            else:
                air_canvas.lift_pen()
                last_gesture_name, last_confidence = "None", 0.0

            frame = air_canvas.overlay_on(frame)
            frame = air_canvas.draw_ui(frame)

            fps = fps_counter.update()
            draw_hud(frame, fps, last_gesture_name, last_confidence,
                     volume_pct, brightness_pct, history)

            cv2.putText(frame, "AIR DRAWING MODE (press 'd' to exit)", (10, h - 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            cv2.imshow(config.WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key != 255 and config.DEBUG_KEYS:
                print(f"[Key] pressed code={key} char={chr(key) if 32 <= key < 127 else '?'}")
            if key == ord('q') or key == ord('Q'):
                break
            elif key == ord('d') or key == ord('D'):
                air_draw_mode = False
                air_canvas.lift_pen()
                print("[Info] Air Drawing mode OFF.")
            elif key == ord('c') or key == ord('C'):
                air_canvas.clear()
            elif key == ord('s') or key == ord('S'):
                path = air_canvas.save()
                print(f"[Air Drawing] Saved to {path}")
                history.log("Drawing_Saved")
            elif key == ord('+') or key == ord('='):
                air_canvas.increase_thickness()
            elif key == ord('-') or key == ord('_'):
                air_canvas.decrease_thickness()
            elif ord('1') <= key <= ord('5'):
                air_canvas.set_color_index(key - ord('1'))
            elif key == ord('f') or key == ord('F'):
                is_fullscreen = not is_fullscreen
                cv2.setWindowProperty(
                    config.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
                )
                if not is_fullscreen:
                    cv2.resizeWindow(config.WINDOW_NAME, 1280, 720)

            continue  # skip the normal control section below entirely

        # =====================================================================
        # NORMAL TOUCHLESS CONTROL MODE
        # =====================================================================

        # ---------------------- Two-hand gestures (zoom) ----------------------
        if len(hands_data) == 2:
            two_hand_name, two_hand_conf, span = classify_two_hand_gesture(hands_data)
            if two_hand_name and zoom_cd.ready():
                if span > 220:
                    system_ctrl.zoom_in()
                    history.log("Zoom_In")
                    zoom_cd.trigger()
                elif span < 60:
                    system_ctrl.zoom_out()
                    history.log("Zoom_Out")
                    zoom_cd.trigger()
            gesture_name, confidence = two_hand_name or "None", two_hand_conf

        # ---------------------- Single-hand gestures ----------------------
        elif len(hands_data) == 1:
            hand = hands_data[0]
            landmarks = hand["landmarks"]
            label = hand["label"]
            fingers = tracker.fingers_up(landmarks, label)

            # Prefer the custom-trained ML model if available, else rule engine
            if ml_classifier.is_available():
                feats = landmarks_to_feature_vector(landmarks)
                ml_name, ml_conf = ml_classifier.predict(feats)
                if ml_name and ml_conf > 0.6:
                    gesture_name, confidence = ml_name, ml_conf
                else:
                    gesture_name, confidence = classify_static_gesture(landmarks, fingers)
            else:
                gesture_name, confidence = classify_static_gesture(landmarks, fingers)

            stable_gesture = smoother.update(gesture_name)
            index_tip = landmarks[8]

            # ---- Move mouse: only index finger up ----
            if stable_gesture == "Point_Index":
                mouse.move(index_tip[0], index_tip[1], w, h)
                mouse.stop_drag()
                swipe_tracker.update(index_tip, time.time())
                swipe = swipe_tracker.detect_swipe()
                if swipe and action_cd.ready():
                    if swipe == "Swipe_Left":
                        media_ctrl.previous_track()
                        history.log("Previous_Track")
                    else:
                        media_ctrl.next_track()
                        history.log("Next_Track")
                    action_cd.trigger()

            # ---- Left click / drag ----
            elif stable_gesture == "Pinch_Index":
                if click_cd.ready():
                    mouse.left_click()
                    history.log("Left_Click")
                    click_cd.trigger()
                mouse.start_drag()

            # ---- Right click ----
            elif stable_gesture == "Pinch_Middle":
                mouse.stop_drag()
                if click_cd.ready():
                    mouse.right_click()
                    history.log("Right_Click")
                    click_cd.trigger()

            # ---- Scroll: index+middle fingers up ----
            elif stable_gesture == "Two_Fingers":
                mouse.stop_drag()
                mid_y = (landmarks[8][1] + landmarks[12][1]) / 2
                center_y = h / 2
                offset = center_y - mid_y  # positive = hand above center -> scroll up
                if abs(offset) > 25:
                    mouse.scroll(offset / 15)

            # ---- Three fingers: presentation slide control via swipe ----
            elif stable_gesture == "Three_Fingers":
                mouse.stop_drag()
                swipe_tracker.update(index_tip, time.time())
                swipe = swipe_tracker.detect_swipe()
                if swipe and action_cd.ready():
                    if swipe == "Swipe_Left":
                        system_ctrl.previous_slide()
                        history.log("Previous_Slide")
                    else:
                        system_ctrl.next_slide()
                        history.log("Next_Slide")
                    action_cd.trigger()

            # ---- Thumb+pinky: volume (right hand) / brightness (left hand) ----
            elif stable_gesture == "Thumb_Pinky":
                mouse.stop_drag()
                thumb_tip = landmarks[4]
                pinky_tip = landmarks[20]
                d = distance(thumb_tip, pinky_tip)
                pct = int(map_range(d, config.DIST_MIN, config.DIST_MAX, 0, 100))
                if label == "Right":
                    volume_pct = pct
                    volume_ctrl.set_volume_percent(volume_pct)
                else:
                    brightness_pct = pct
                    brightness_ctrl.set_brightness_percent(brightness_pct)

            # ---- Open palm (held): play/pause ----
            elif stable_gesture == "Open_Palm":
                mouse.stop_drag()
                if play_pause_cd.ready():
                    media_ctrl.play_pause()
                    history.log("Play_Pause")
                    play_pause_cd.trigger()

            # ---- Fist (held): screenshot ----
            elif stable_gesture == "Fist":
                mouse.stop_drag()
                if screenshot_cd.ready():
                    system_ctrl.take_screenshot()
                    history.log("Screenshot")
                    screenshot_cd.trigger()

            else:
                mouse.stop_drag()
                swipe_tracker.reset()

            last_gesture_name, last_confidence = stable_gesture, confidence

        else:
            mouse.stop_drag()
            swipe_tracker.reset()
            last_gesture_name, last_confidence = "None", 0.0

        fps = fps_counter.update()
        draw_hud(frame, fps, last_gesture_name, last_confidence,
                 volume_pct, brightness_pct, history)

        if show_help:
            help_lines = [
                "Point (index only): move cursor | Pinch thumb+index: click/drag",
                "Pinch thumb+middle: right-click | Index+middle up: scroll",
                "Thumb+pinky (R/L hand): volume/brightness | Open palm: play/pause",
                "Fist: screenshot | Swipe (pointing): prev/next track",
                "3 fingers + swipe: prev/next slide | 2 hands spread/close: zoom",
                "Press 'f' fullscreen, 'd' air-draw mode, 'h' hide help, 'w' switch window, 'q' quit",
            ]
            y0 = h - 20 * len(help_lines) - 10
            for i, line in enumerate(help_lines):
                cv2.putText(frame, line, (10, y0 + i * 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 255, 180), 1)

        cv2.imshow(config.WINDOW_NAME, frame)

        key = cv2.waitKey(1) & 0xFF
        if key != 255 and config.DEBUG_KEYS:
            print(f"[Key] pressed code={key} char={chr(key) if 32 <= key < 127 else '?'}")
        if key == ord('q') or key == ord('Q'):
            break
        elif key == ord('h') or key == ord('H'):
            show_help = not show_help
        elif key == ord('w') or key == ord('W'):
            system_ctrl.switch_window()
            history.log("Switch_Window")
        elif key == ord('d') or key == ord('D'):
            air_draw_mode = True
            air_canvas.lift_pen()
            history.log("Air_Draw_Mode_On")
            print("[Info] Air Drawing mode ON - click the video window first if keys don't respond.")
        elif key == ord('f') or key == ord('F'):
            is_fullscreen = not is_fullscreen
            cv2.setWindowProperty(
                config.WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
            )
            if not is_fullscreen:
                cv2.resizeWindow(config.WINDOW_NAME, 1280, 720)

    cap.release()
    cv2.destroyAllWindows()
    tracker.close()


if __name__ == "__main__":
    main()
