"""
Train a YOLOv8 hand-gesture detector on the merged dataset.
Run merge.py first. Results go to runs/detect/trainN/.
"""
import multiprocessing
import os

import torch
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    # Use the GPU when there is one, otherwise fall back to the CPU instead of crashing.
    if torch.cuda.is_available():
        device = 0
        print("CUDA device:", torch.cuda.get_device_name(0))
    else:
        device = "cpu"
        print("CUDA not available - training on CPU (this will be slow)")

    model = YOLO(os.path.join(BASE_DIR, "yolov8n.pt"))
    print("Model loaded")

    model.train(
        data=os.path.join(BASE_DIR, "data.yaml"),
        project=os.path.join(BASE_DIR, "runs", "detect"),
        name="train",
        epochs=60,
        imgsz=640,
        batch=12,
        device=device,
        # Validation must stay on: with val=False every metric is logged as 0
        # and best.pt cannot be chosen by accuracy.
        val=True,
        # Each dataloader worker is a separate Python process on Windows;
        # too many of them runs out of memory, so keep this low.
        workers=2,
    )

    best = os.path.join(str(model.trainer.save_dir), "weights", "best.pt")
    print("\nTraining finished. Best model:", best)
    print(f'Try it with:  python webcam.py "{best}"')


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
