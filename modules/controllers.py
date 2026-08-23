"""
Controllers
-----------
Wraps all the "act on the operating system" side of the project: moving
the mouse, clicking, scrolling, changing volume/brightness, media keys,
screenshots, launching apps and switching windows.

Every controller degrades gracefully: if an optional dependency isn't
available on the current OS (e.g. pycaw is Windows-only) the feature
prints a one-time warning instead of crashing the whole app.
"""

import os
import platform
import subprocess
import time
import datetime

import pyautogui

import config

pyautogui.FAILSAFE = False
SCREEN_W, SCREEN_H = pyautogui.size()
OS_NAME = platform.system()  # 'Windows', 'Darwin', 'Linux'


# ============================== Mouse Controller ==============================

class MouseController:
    def __init__(self):
        self.prev_x, self.prev_y = 0, 0
        self.curr_x, self.curr_y = 0, 0
        self.last_click_time = 0
        self.last_left_click_time = 0
        self.dragging = False

    def move(self, frame_x, frame_y, frame_w, frame_h):
        """Map a fingertip position (in webcam-frame pixels) to the screen
        and move the mouse there with simple smoothing."""
        fr = config.FRAME_REDUCTION
        x = pyautogui_interp(frame_x, fr, frame_w - fr, 0, SCREEN_W)
        y = pyautogui_interp(frame_y, fr, frame_h - fr, 0, SCREEN_H)

        self.curr_x = self.prev_x + (x - self.prev_x) / config.SMOOTHENING
        self.curr_y = self.prev_y + (y - self.prev_y) / config.SMOOTHENING

        pyautogui.moveTo(SCREEN_W - self.curr_x if config.FLIP_CAMERA else self.curr_x,
                          self.curr_y)
        self.prev_x, self.prev_y = self.curr_x, self.curr_y

    def left_click(self):
        now = time.time()
        if now - self.last_click_time < config.CLICK_COOLDOWN:
            return False
        # double click detection
        if now - self.last_left_click_time < config.DOUBLE_CLICK_WINDOW:
            pyautogui.doubleClick()
            self.last_left_click_time = 0
        else:
            pyautogui.click()
            self.last_left_click_time = now
        self.last_click_time = now
        return True

    def right_click(self):
        now = time.time()
        if now - self.last_click_time < config.CLICK_COOLDOWN:
            return False
        pyautogui.rightClick()
        self.last_click_time = now
        return True

    def start_drag(self):
        if not self.dragging:
            pyautogui.mouseDown()
            self.dragging = True

    def stop_drag(self):
        if self.dragging:
            pyautogui.mouseUp()
            self.dragging = False

    def scroll(self, direction):
        """direction > 0 scrolls up, < 0 scrolls down."""
        pyautogui.scroll(int(direction))


def pyautogui_interp(value, in_min, in_max, out_min, out_max):
    value = max(min(value, in_max), in_min)
    if in_max == in_min:
        return out_min
    return (value - in_min) * (out_max - out_min) / (in_max - in_min) + out_min


# ============================== Volume Controller ==============================

class VolumeController:
    """
    Cross-platform-ish system volume control.
    - Windows: uses pycaw if installed.
    - macOS: uses `osascript`.
    - Linux: uses `amixer`.
    Falls back to media keys if nothing else works.
    """

    def __init__(self):
        self.backend = None
        self._volume_iface = None

        if OS_NAME == "Windows":
            try:
                from ctypes import cast, POINTER
                from comtypes import CLSCTX_ALL
                from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

                devices = AudioUtilities.GetSpeakers()
                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                self._volume_iface = cast(interface, POINTER(IAudioEndpointVolume))
                self.backend = "pycaw"
            except Exception:
                self.backend = "keys"
        elif OS_NAME == "Darwin":
            self.backend = "osascript"
        elif OS_NAME == "Linux":
            self.backend = "amixer"
        else:
            self.backend = "keys"

    def set_volume_percent(self, percent):
        percent = max(0, min(100, int(percent)))
        try:
            if self.backend == "pycaw":
                # pycaw expects a scalar 0.0 - 1.0
                self._volume_iface.SetMasterVolumeLevelScalar(percent / 100.0, None)
            elif self.backend == "osascript":
                subprocess.run(["osascript", "-e", f"set volume output volume {percent}"],
                                check=False)
            elif self.backend == "amixer":
                subprocess.run(["amixer", "-D", "pulse", "sset", "Master", f"{percent}%"],
                                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                # crude fallback: nudge with media keys
                pyautogui.press("volumeup" if percent > 50 else "volumedown")
        except Exception as e:
            print(f"[VolumeController] Could not set volume: {e}")


# ============================== Brightness Controller ==============================

class BrightnessController:
    def __init__(self):
        try:
            import screen_brightness_control as sbc
            self.sbc = sbc
            self.available = True
        except Exception:
            self.sbc = None
            self.available = False

    def set_brightness_percent(self, percent):
        percent = max(0, min(100, int(percent)))
        if not self.available:
            return
        try:
            self.sbc.set_brightness(percent)
        except Exception as e:
            print(f"[BrightnessController] Could not set brightness: {e}")


# ============================== Media Controller ==============================

class MediaController:
    @staticmethod
    def play_pause():
        pyautogui.press("playpause")

    @staticmethod
    def next_track():
        pyautogui.press("nexttrack")

    @staticmethod
    def previous_track():
        pyautogui.press("prevtrack")


# ============================== Misc System Controller ==============================

class SystemController:
    def __init__(self):
        os.makedirs(config.SCREENSHOT_DIR, exist_ok=True)

    def take_screenshot(self):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(config.SCREENSHOT_DIR, f"gesture_screenshot_{timestamp}.png")
        img = pyautogui.screenshot()
        img.save(path)
        print(f"[Screenshot] Saved to {path}")
        return path

    def switch_window(self):
        if OS_NAME == "Darwin":
            pyautogui.hotkey("command", "tab")
        else:
            pyautogui.hotkey("alt", "tab")

    def zoom_in(self):
        pyautogui.hotkey("ctrl", "+")

    def zoom_out(self):
        pyautogui.hotkey("ctrl", "-")

    def next_slide(self):
        pyautogui.press("right")

    def previous_slide(self):
        pyautogui.press("left")

    def launch_app(self, app_path_or_name):
        try:
            if OS_NAME == "Windows":
                os.startfile(app_path_or_name)  # noqa: F821 (Windows only)
            elif OS_NAME == "Darwin":
                subprocess.Popen(["open", "-a", app_path_or_name])
            else:
                subprocess.Popen([app_path_or_name])
        except Exception as e:
            print(f"[SystemController] Could not launch '{app_path_or_name}': {e}")
