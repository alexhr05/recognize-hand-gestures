"""
Real-time hand-gesture recognition from the webcam. Press q to quit.

    python webcam.py                       # uses DEFAULT_MODEL
    python webcam.py path/to/best.pt       # uses another trained model
"""
import os
import sys

import cv2
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Best fully trained model so far: 50 epochs, mAP50 0.995 / mAP50-95 0.72,
# 6 classes (hand_down, hand_left, hand_right, hand_stop, hand_stop_2, hand_up).
DEFAULT_MODEL = os.path.join(BASE_DIR, "runs", "detect", "train10", "weights", "best.pt")

CAMERA_INDEX = 0
CONFIDENCE = 0.4


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    if not os.path.isfile(model_path):
        raise SystemExit(f"Model not found: {model_path}")

    model = YOLO(model_path)
    print("Model:", model_path)
    print("Classes:", model.names)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {CAMERA_INDEX}. "
                         "Is it connected or used by another app?")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera stopped sending frames.")
                break

            results = model(frame, conf=CONFIDENCE, verbose=False)
            cv2.imshow("Hand Gesture Recognition (q to quit)", results[0].plot())

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
