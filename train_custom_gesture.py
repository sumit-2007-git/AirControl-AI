"""
train_custom_gesture.py
------------------------
Lets a user record their OWN gesture samples from the webcam and trains
a Random Forest classifier on top of them, satisfying the
"Custom Gesture Training" + "Personalized Recognition" features.

Usage
-----
1) Collect samples for one or more gesture names:
       python train_custom_gesture.py collect --label "thumbs_sideways" --samples 150

   Press 'q' at any time to stop collecting early.

2) Once you've collected samples for all the gestures you want, train:
       python train_custom_gesture.py train

   This produces:
       models/custom_gesture_model.pkl
       models/custom_gesture_labels.pkl

   main.py will automatically pick these up on the next run and blend
   them with (or override) the built-in rule-based gestures.
"""

import argparse
import csv
import os
import time

import cv2
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from modules.hand_tracker import HandTracker
from modules.gesture_recognizer import landmarks_to_feature_vector
import config

DATA_DIR = "data"
DATA_FILE = os.path.join(DATA_DIR, "custom_gesture_samples.csv")
MODEL_PATH = os.path.join("models", "custom_gesture_model.pkl")
LABELS_PATH = os.path.join("models", "custom_gesture_labels.pkl")


def collect(label, num_samples):
    os.makedirs(DATA_DIR, exist_ok=True)
    file_exists = os.path.exists(DATA_FILE)

    cap = cv2.VideoCapture(config.CAM_INDEX)
    cap.set(3, config.CAM_WIDTH)
    cap.set(4, config.CAM_HEIGHT)
    tracker = HandTracker(max_hands=1)

    collected = 0
    print(f"Collecting {num_samples} samples for gesture '{label}'. Show the gesture to the camera.")
    print("Press 'q' to stop early.")

    with open(DATA_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            n_features = 21 * 3
            header = [f"f{i}" for i in range(n_features)] + ["label"]
            writer.writerow(header)

        while collected < num_samples:
            ok, frame = cap.read()
            if not ok:
                continue
            if config.FLIP_CAMERA:
                frame = cv2.flip(frame, 1)

            frame = tracker.find_hands(frame, draw=True)
            hands_data = tracker.get_hands_data(frame)

            if hands_data:
                feats = landmarks_to_feature_vector(hands_data[0]["landmarks"])
                writer.writerow(feats + [label])
                collected += 1

            cv2.putText(frame, f"Label: {label}  Samples: {collected}/{num_samples}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Collecting Gesture Samples", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            time.sleep(0.03)

    cap.release()
    cv2.destroyAllWindows()
    tracker.close()
    print(f"Done. Collected {collected} samples for '{label}'. Saved to {DATA_FILE}")


def train():
    if not os.path.exists(DATA_FILE):
        print(f"No data file found at {DATA_FILE}. Run 'collect' first.")
        return

    X, y = [], []
    with open(DATA_FILE, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            *features, label = row
            X.append([float(v) for v in features])
            y.append(label)

    X = np.array(X)
    unique_labels = sorted(set(y))
    label_to_idx = {lab: i for i, lab in enumerate(unique_labels)}
    y_idx = np.array([label_to_idx[lab] for lab in y])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_idx, test_size=0.2, random_state=42, stratify=y_idx if len(unique_labels) > 1 else None
    )

    clf = RandomForestClassifier(n_estimators=150, random_state=42)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Trained on {len(X_train)} samples, tested on {len(X_test)}. Accuracy: {acc*100:.1f}%")

    os.makedirs("models", exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(unique_labels, LABELS_PATH)
    print(f"Saved model to {MODEL_PATH} and labels to {LABELS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect samples and train custom gestures.")
    sub = parser.add_subparsers(dest="command", required=True)

    collect_p = sub.add_parser("collect", help="Collect gesture samples from webcam")
    collect_p.add_argument("--label", required=True, help="Name of the gesture, e.g. 'peace_reverse'")
    collect_p.add_argument("--samples", type=int, default=150, help="Number of samples to collect")

    sub.add_parser("train", help="Train a classifier on collected samples")

    args = parser.parse_args()

    if args.command == "collect":
        collect(args.label, args.samples)
    elif args.command == "train":
        train()
