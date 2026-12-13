"""Convert an Ultralytics Platform NDJSON export into a YOLOv8 dataset folder."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import requests


def safe_name(name: str) -> str:
    name = Path(name).name
    return name or "image.jpg"


def main() -> int:
    parser = argparse.ArgumentParser()
    default_export = Path(__file__).resolve().parent / "datasets" / "camera-captured-bond-paper-images.ndjson"
    parser.add_argument("export", type=Path, nargs="?", default=default_export)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, help="Only download this many images")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue an existing partial conversion")
    args = parser.parse_args()
    if args.output is None:
        args.output = args.export.with_name(f"{args.export.stem}-yolo")

    if not args.export.is_file():
        print(f"Export file not found: {args.export}", file=sys.stderr)
        return 2

    records = [json.loads(line) for line in args.export.read_text().splitlines() if line.strip()]
    dataset = next((record for record in records if record.get("type") == "dataset"), None)
    images = [record for record in records if record.get("type") == "image"]
    if not dataset:
        print("The export does not contain dataset metadata.", file=sys.stderr)
        return 2

    class_names = dataset["class_names"]
    names = [class_names[str(i)] for i in range(len(class_names))]

    if args.output.exists() and args.replace:
        shutil.rmtree(args.output)
    elif args.output.exists() and not args.resume:
        print(f"Output already exists: {args.output}", file=sys.stderr)
        print("Use --resume to continue it or --replace to start over.", file=sys.stderr)
        return 2

    for split in ("train", "val", "test"):
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)

    data_yaml = args.output / "data.yaml"
    data_yaml.write_text(
        "\n".join([
            f"path: {args.output.resolve().as_posix()}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "names:",
            *[f"  {i}: {name}" for i, name in enumerate(names)],
            "",
        ]),
        encoding="utf-8",
    )

    selected = images[:args.limit] if args.limit else images
    for index, image in enumerate(selected, 1):
        split = image.get("split", "train")
        if split not in ("train", "val", "test"):
            split = "train"

        filename = safe_name(image["file"])
        image_path = args.output / "images" / split / filename
        label_path = args.output / "labels" / split / (image_path.stem + ".txt")

        print(f"\rDownloading image {index}/{len(selected)}", end="", flush=True)

        if not image_path.exists():
            with requests.get(image["url"], stream=True, timeout=120) as response:
                response.raise_for_status()
                with image_path.open("wb") as file:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            file.write(chunk)

        lines = []
        boxes = image.get("annotations", {}).get("boxes", [])
        for box in boxes:
            class_id, x, y, w, h = box
            lines.append(f"{int(class_id)} {x} {y} {w} {h}")
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    print()
    print(f"Created YOLO dataset at: {args.output.resolve()}")
    print(f"Images: {len(selected)} | Classes: {names}")
    print(f"Train/validation config: {data_yaml.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())