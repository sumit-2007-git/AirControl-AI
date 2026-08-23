# AirControl AI 🖐️
### Real-Time Touchless Computer Control Using Hand Gestures

AirControl AI turns a normal webcam into a touchless input device. It uses
**MediaPipe** for real-time hand landmark tracking, a lightweight rule-based
(and optionally ML-trained) gesture classifier, and **PyAutoGUI** to convert
recognized gestures into real mouse, keyboard, volume, brightness and media
commands.

---

## 1. Features Implemented

| Category | Features |
|---|---|
| **Core Gestures** | Hand detection, finger detection, gesture recognition, mouse move, left click, right click, double click, drag & drop, scrolling, volume control, brightness control, play/pause, next/previous track, screenshot, window switching, zoom in/out, presentation control |
| **AI / ML** | Real-time gesture classification, custom gesture training (`train_custom_gesture.py`), personalized recognition, confidence score display, unknown-gesture handling, two-hand detection & gestures, dynamic gesture recognition (swipes), gesture smoothing, FPS / performance overlay |
| **Advanced** | ✏️ **Air Drawing** — draw in mid-air with your fingertip, multiple colors, adjustable brush size, eraser, clear canvas, save as PNG (press `d` to toggle) |
| **Extras** | Gesture command history log (on-screen, with timestamps), modular architecture ready for virtual keyboard / virtual calculator extensions |

> App launching and a couple of window-manager actions are exposed as reusable
> functions in `modules/controllers.py` (`SystemController.launch_app`,
> `switch_window`) — wire them to whichever gesture you like in `main.py`.

---

## 2. Project Structure

```
AirControl_AI/
├── main.py                     # entry point - run this
├── train_custom_gesture.py     # collect samples + train your own gestures
├── config.py                   # all tunable thresholds/settings
├── requirements.txt
├── modules/
│   ├── hand_tracker.py         # MediaPipe wrapper (landmarks, finger-up state)
│   ├── gesture_recognizer.py   # rule-based static/dynamic gesture logic
│   ├── ml_classifier.py        # optional trained-model gesture classifier
│   ├── air_draw.py             # Air Drawing canvas (mid-air sketching)
│   ├── controllers.py          # mouse / volume / brightness / media / system
│   └── utils.py                # FPS counter, smoothing, cooldowns, math helpers
├── data/                       # custom gesture training samples (CSV) go here
├── models/                     # trained custom_gesture_model.pkl + hand model go here
├── screenshots/                # gesture-triggered screenshots are saved here
└── drawings/                   # Air Drawing saves land here (auto-created)
```

---

## 3. Installation

Works with **Python 3.9 through 3.13**. Under the hood, MediaPipe removed its
old `solutions.hands` API in the versions that support Python 3.13+, so this
project uses MediaPipe's current **Tasks API** (`HandLandmarker`) instead.
The first time you run the app, it will automatically download a small
(~8 MB) `hand_landmarker.task` model file into `models/` — this needs an
internet connection once; after that it works fully offline.

```bash
cd AirControl_AI
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

**Linux users:** volume control uses `amixer` (from `alsa-utils`), usually
already installed. If not: `sudo apt install alsa-utils`.

**macOS users:** volume control uses the built-in `osascript` — no extra
install needed.

**Windows users:** `pycaw` + `comtypes` (already in requirements.txt) give
proper system volume control via the Windows Core Audio API.

---

## 4. Running the App

```bash
python main.py
```

A window opens showing your webcam feed with hand landmarks, the currently
recognized gesture, its confidence score, live FPS, and current
volume/brightness. Command history is shown in the top-right corner.

### Gesture Guide

| Gesture | Action |
|---|---|
| ☝️ Index finger only, move hand | Move mouse cursor |
| 🤏 Pinch thumb + index | Left click (hold to drag, quick double-pinch = double click) |
| 🤏 Pinch thumb + middle | Right click |
| ✌️ Index + middle up, move hand vertically | Scroll up / down |
| 🤙 Thumb + pinky extended (right hand), move up/down | Volume control |
| 🤙 Thumb + pinky extended (left hand), move up/down | Brightness control |
| ✋ Open palm, held | Play / pause media |
| ✊ Fist, held | Take a screenshot |
| ☝️ Point + fast horizontal swipe | Next / previous track |
| 🖖 Three fingers up + swipe | Next / previous presentation slide |
| 🖐️🖐️ Two hands, spread index fingers apart | Zoom in |
| 🖐️🖐️ Two hands, bring index fingers together | Zoom out |

**Keyboard shortcuts:** `f` toggle fullscreen, `d` toggle Air Drawing mode,
`h` toggle help overlay, `w` switch window (Alt+Tab), `q` quit.

---

## 5. Air Drawing ✏️

Press **`d`** at any time to enter Air Drawing mode — a mid-air sketchpad
using just your fingertip. While active, all the mouse/system gestures above
are paused and replaced with:

| Gesture / Key | Action |
|---|---|
| ☝️ Point with index finger, move hand | Draw a stroke |
| 🤏 Pinch thumb + index | Eraser (big soft eraser) |
| ✊ Fist, held | Clear the whole canvas |
| `1` – `5` | Pick a color (red, green, blue, yellow, white) |
| `+` / `-` | Increase / decrease brush size |
| `s` | Save the drawing as a PNG to `drawings/` |
| `d` | Exit Air Drawing mode, back to normal control |

---

## 6. Adding Your Own Custom Gesture (ML Training)

The rule-based engine covers the default vocabulary above, but you can teach
the app a brand-new, personalized gesture using a Random Forest classifier:

```bash
# 1. Record ~150 samples of your gesture in front of the webcam
python train_custom_gesture.py collect --label "peace_sideways" --samples 150

# 2. Train the model on everything you've collected so far
python train_custom_gesture.py train
```

This produces `models/custom_gesture_model.pkl`. The next time you run
`main.py`, it is loaded automatically and blended with the built-in gestures
(the trained model is tried first; if its confidence is low, the app falls
back to the rule-based classifier). Map your new label to an action inside
the single-hand gesture block in `main.py`.

---

## 7. Recommended Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main language |
| OpenCV | Webcam capture & rendering |
| MediaPipe | Hand landmark detection & tracking |
| NumPy | Numerical / feature processing |
| Scikit-learn | Custom gesture ML classification |
| PyAutoGUI | Mouse / keyboard automation |
| screen-brightness-control | Screen brightness control |
| pycaw (Windows) / osascript (macOS) / amixer (Linux) | System volume control |
| Joblib | Saving/loading trained ML models |

### ML Architecture

```
Webcam → OpenCV → MediaPipe Hand Landmarks → Feature Extraction
       → Rule Engine  ⇄  ML Classifier (Random Forest, optional)
       → Gesture Prediction → Gesture Smoothing → Command Mapping
       → Computer Action (PyAutoGUI / OS APIs)
```

---

## 8. Tuning

Almost every threshold (pinch distance, click cooldowns, smoothing, camera
resolution, confidence thresholds, etc.) lives in `config.py` — tweak values
there instead of digging through the code.

## 9. Troubleshooting

- **Cursor is jittery** → increase `SMOOTHENING` in `config.py`.
- **Clicks fire twice** → increase `CLICK_COOLDOWN`.
- **Hand not detected** → improve lighting, move closer to the camera, or
  lower `DETECTION_CONFIDENCE` slightly in `config.py`.
- **Volume control does nothing on Linux** → confirm `amixer -D pulse sset
  Master 50%` works from your terminal; adjust the mixer control name in
  `modules/controllers.py` if your system uses a different one (e.g. `PCM`).
- **MediaPipe install fails** → make sure you're on Python 3.9–3.11 (64-bit).
- **Pressing `d` (or other keys) does nothing** → the video window needs
  keyboard focus, not the terminal. Click once on the webcam window, then
  press the key. `config.py` has a `DEBUG_KEYS = True` flag — with it on,
  every keypress the window detects is printed to the terminal, so you can
  confirm whether the key is even being received. If nothing prints no
  matter what you press, your OpenCV build's GUI backend isn't receiving
  events; try `pip install --force-reinstall opencv-python` (not the
  `-headless` variant).

---

## 10. Disclaimer

This project automates real mouse/keyboard/system actions on your computer.
Test it in a safe environment first, and keep the OpenCV preview window
focused so you can quickly quit with `q` if a gesture is misclassified.
