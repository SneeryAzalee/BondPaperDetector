"""Train a lightweight YOLO bond-paper detector for the SheetBox Android app.

Example:
  python train_bond_paper_detector.py
  python train_bond_paper_detector.py --epochs 100 --batch 16

Convert a trained checkpoint separately with convert_bond_paper_detector.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "camera-captured-bond-paper-images-yolo" / "data.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "training"


def validate_dataset(data_file: Path) -> tuple[list[str], dict[str, int]]:
    if not data_file.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_file}")

    cfg = yaml.safe_load(data_file.read_text(encoding="utf-8")) or {}
    raw_names = cfg.get("names")
    if isinstance(raw_names, dict):
        class_names = [str(raw_names[k]) for k in sorted(raw_names)]
    elif isinstance(raw_names, list):
        class_names = [str(n) for n in raw_names]
    else:
        raise ValueError("data.yaml must contain named classes")

    path_value = cfg.get("path")
    if path_value:
        candidate = Path(str(path_value))
        dataset_root = candidate if candidate.is_absolute() else (Path.cwd() / candidate).resolve()
    else:
        dataset_root = data_file.parent

    split_counts = {}
    for split in ("train", "val"):
        split_path = cfg.get(split, f"images/{split}")
        image_dir = Path(str(split_path))
        if not image_dir.is_absolute():
            image_dir = dataset_root / image_dir
        count = sum(
            1 for p in image_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        split_counts[split] = count
        if count == 0:
            raise FileNotFoundError(f"No {split} images found in: {image_dir}")

    return class_names, split_counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a mobile-ready YOLO bond-paper detector")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", default="yolo26n.pt", help="YOLO checkpoint (default: yolo26n.pt)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, help="Batch size (16 fits 6 GB RTX 4050 cleanly)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--project", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--name", default="sheetbox-yolo26n")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        names, counts = validate_dataset(args.data.resolve())
    except (FileNotFoundError, ValueError) as error:
        print(f"Dataset error: {error}", file=sys.stderr)
        return 2

    print(f"Classes: {names}")
    print(f"Training images: {counts['train']}")
    print(f"Validation images: {counts['val']}")

    if torch.cuda.is_available():
        print(f"GPU available: {torch.cuda.get_device_name(0)}")
    else:
        print("GPU unavailable: training on CPU")

    args.project.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    results = model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        patience=args.patience,
        project=str(args.project),
        name=args.name,
        exist_ok=args.resume,
        resume=args.resume,
        cache="ram",
        plots=True,
        save=True,
        amp=(args.device != "cpu"),
    )

    best_model = Path(results.save_dir) / "weights" / "best.pt"
    print(f"Best PyTorch model: {best_model}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())