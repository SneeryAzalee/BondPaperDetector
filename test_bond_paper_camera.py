"""Run a trained bond-paper detector on a live webcam feed.

Example:
  python test_bond_paper_camera.py
  python test_bond_paper_camera.py path/to/best.pt --camera 1 --conf 0.4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_ROOT / "training" / "sheetbox-yolo26n" / "weights" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test a trained detector with a live webcam")
    parser.add_argument("model", nargs="?", type=Path, default=DEFAULT_MODEL, help="Trained .pt checkpoint")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument(
        "--device",
        default="0" if torch.cuda.is_available() else "cpu",
        help="Inference device, e.g. 0 or cpu",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = args.model.resolve()
    if not model_path.is_file():
        print(f"Model checkpoint not found: {model_path}", file=sys.stderr)
        return 2
    if not 0 <= args.conf <= 1:
        print("--conf must be between 0 and 1", file=sys.stderr)
        return 2

    model = YOLO(model_path)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        print(
            f"Could not open camera {args.camera}. Check that it is connected and not in use.",
            file=sys.stderr,
        )
        return 1

    print("Camera preview running. Press q or Esc to quit.")
    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Could not read a frame from the camera.", file=sys.stderr)
                return 1

            result = model.predict(
                frame,
                conf=args.conf,
                imgsz=args.imgsz,
                device=args.device,
                verbose=False,
            )[0]
            cv2.imshow("Bond Paper Detector", result.plot())

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
