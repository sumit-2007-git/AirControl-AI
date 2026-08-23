"""
AirCanvas
---------
Implements the "Air Drawing" feature: lets the user draw on a persistent
transparent canvas using their fingertip in mid-air, which is then
blended on top of the live webcam feed.

Usage pattern (see main.py):
    canvas = AirCanvas(width, height)
    canvas.draw_point(index_fingertip)      # while "pen down" gesture held
    canvas.lift_pen()                       # when gesture changes (pen up)
    frame = canvas.overlay_on(frame)        # blend canvas onto the frame
"""

import os
import time

import cv2
import numpy as np


# A small default palette the user can cycle through with number keys 1-5
DEFAULT_PALETTE = [
    (0, 0, 255),      # red      (BGR)
    (0, 255, 0),      # green
    (255, 0, 0),      # blue
    (0, 255, 255),    # yellow
    (255, 255, 255),  # white
]


class AirCanvas:
    def __init__(self, width, height, save_dir="drawings"):
        self.width = width
        self.height = height
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)

        self.color_idx = 0
        self.color = DEFAULT_PALETTE[self.color_idx]
        self.thickness = 6
        self.eraser_thickness = 40

        self.prev_point = None
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    # ------------------------------ drawing ------------------------------

    def draw_point(self, point, erase=False):
        """Draw (or erase) a line segment from the previous point to this
        one. Call every frame while the 'pen' is down; call lift_pen()
        when the user stops drawing so the next stroke starts fresh."""
        point = (int(point[0]), int(point[1]))

        if self.prev_point is None:
            self.prev_point = point
            return

        color = (0, 0, 0) if erase else self.color
        thickness = self.eraser_thickness if erase else self.thickness

        cv2.line(self.canvas, self.prev_point, point, color, thickness)
        self.prev_point = point

    def lift_pen(self):
        """Call when the drawing gesture stops, so the next stroke doesn't
        connect to wherever the finger last was."""
        self.prev_point = None

    def clear(self):
        self.canvas[:] = 0
        self.prev_point = None

    # ------------------------------ color / size ------------------------------

    def next_color(self):
        self.color_idx = (self.color_idx + 1) % len(DEFAULT_PALETTE)
        self.color = DEFAULT_PALETTE[self.color_idx]

    def set_color_index(self, idx):
        if 0 <= idx < len(DEFAULT_PALETTE):
            self.color_idx = idx
            self.color = DEFAULT_PALETTE[idx]

    def increase_thickness(self):
        self.thickness = min(self.thickness + 2, 40)

    def decrease_thickness(self):
        self.thickness = max(self.thickness - 2, 2)

    # ------------------------------ compositing ------------------------------

    def overlay_on(self, frame):
        """Blend the canvas on top of a BGR frame of the same size."""
        mask = np.any(self.canvas != 0, axis=2)
        frame[mask] = self.canvas[mask]
        return frame

    def draw_ui(self, frame):
        """Draw a small palette / status strip in the bottom-left corner
        so the user can see the active color and brush size."""
        h, w = frame.shape[:2]
        x0, y0 = 10, h - 50

        for i, c in enumerate(DEFAULT_PALETTE):
            cx = x0 + i * 34
            cv2.circle(frame, (cx, y0), 14, c, -1)
            if i == self.color_idx:
                cv2.circle(frame, (cx, y0), 17, (255, 255, 255), 2)

        cv2.putText(frame, f"Brush: {self.thickness}px", (x0 + len(DEFAULT_PALETTE) * 34 + 15, y0 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return frame

    # ------------------------------ save ------------------------------

    def save(self):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.save_dir, f"air_drawing_{timestamp}.png")
        cv2.imwrite(path, self.canvas)
        return path
