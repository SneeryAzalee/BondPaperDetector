"""Convert a trained YOLO bond-paper detector checkpoint for deployment.

Example:
  python convert_bond_paper_detector.py
  python convert_bond_paper_detector.py path/to/best.pt --format tflite
  python convert_bond_paper_detector.py path/to/best.pt --tflite-int8
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_ROOT / "training" / "sheetbox-yolo26n" / "weights" / "best.pt"
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "camera-captured-bond-paper-images-yolo" / "data.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "training"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a trained YOLO bond-paper detector")
    parser.add_argument("model", nargs="?", type=Path, default=DEFAULT_MODEL, help="Trained .pt checkpoint")
    parser.add_argument("--format", choices=("litert", "tflite", "onnx", "ncnn"), default="litert")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Calibration dataset YAML for INT8 export")
    parser.add_argument("--tflite-int8", action="store_true", help="Export INT8 LiteRT/TFLite using calibration images")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Directory for the Android TFLite asset")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = args.model.resolve()
    data_path = args.data.resolve()

    if not model_path.is_file():
        print(f"Model checkpoint not found: {model_path}", file=sys.stderr)
        return 2
    if args.tflite_int8 and args.format not in ("litert", "tflite"):
        print("--tflite-int8 can only be used with --format litert or tflite", file=sys.stderr)
        return 2
    if args.tflite_int8 and not data_path.is_file():
        print(f"Calibration dataset YAML not found: {data_path}", file=sys.stderr)
        return 2

    export_args = {"format": args.format, "imgsz": args.imgsz}
    if args.tflite_int8:
        export_args["int8"] = True
        export_args["data"] = str(data_path)

    try:
        exported = Path(str(YOLO(model_path).export(**export_args)))
        print(f"Mobile export: {exported}")
        if exported.suffix == ".tflite":
            args.output.mkdir(parents=True, exist_ok=True)
            target_asset = args.output / "sheetbox_detector.tflite"
            shutil.copy2(exported, target_asset)
            print(f"Ready for Android assets: {target_asset}")
    except Exception as error:
        print(f"Export failed: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
