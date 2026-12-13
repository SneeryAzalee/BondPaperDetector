"""Download an Ultralytics Platform dataset as an export file.

Prerequisites:
    pip install ultralytics

Authentication:
    Set ULTRALYTICS_API_KEY in your environment, or log in with:
        yolo login

Example:
    python download_ultralytics_dataset.py
    python download_ultralytics_dataset.py --owner sneery --dataset camera-captured-bond-paper-images
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import requests
from ultralytics_platform import Platform


DEFAULT_URL = (
    "https://platform.ultralytics.com/sneery/datasets/camera-captured-bond-paper-images"
)


def parse_dataset_url(url: str) -> tuple[str, str]:
    match = re.search(r"/([^/]+)/datasets/([^/?#]+)/?", urlparse(url).path)
    if not match:
        raise ValueError(
            "Expected a URL like https://platform.ultralytics.com/OWNER/datasets/DATASET"
        )
    return match.group(1), match.group(2)


def field(response: object, *names: str):
    if isinstance(response, dict):
        for name in names:
            if name in response:
                return response[name]
    for name in names:
        value = getattr(response, name, None)
        if value is not None:
            return value
    return None


def download_file(url: str, destination: Path) -> None:
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0

        with destination.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                file.write(chunk)
                downloaded += len(chunk)
                if total:
                    percent = downloaded * 100 // total
                    print(f"\rDownloading: {percent}%", end="", flush=True)
                else:
                    print(f"\rDownloaded: {downloaded // 1024 // 1024} MB", end="", flush=True)

    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download an Ultralytics Platform dataset")
    parser.add_argument("url", nargs="?", default=DEFAULT_URL)
    parser.add_argument("--owner")
    parser.add_argument("--dataset")
    parser.add_argument("--api-key", default=os.getenv("ULTRALYTICS_API_KEY"))
    parser.add_argument("--output", type=Path, default=Path("datasets"))
    parser.add_argument("--version", type=int, help="Download a saved dataset version")
    parser.add_argument("--extract", action="store_true", help="Extract a ZIP export")
    args = parser.parse_args()

    owner = args.owner
    dataset = args.dataset
    if owner is None or dataset is None:
        try:
            owner, dataset = parse_dataset_url(args.url)
        except ValueError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 2

    args.output.mkdir(parents=True, exist_ok=True)
    client = Platform(api_key=args.api_key)

    try:
        client.datasets.retrieve(owner, dataset)
        if args.version:
            export = client.datasets.export(owner, dataset, v=args.version)
        else:
            export = client.datasets.export(owner, dataset)

        download_url = field(export, "downloadUrl", "download_url", "url")
        if not download_url:
            raise RuntimeError(
                f"The API did not return a download URL. Response: {export!r}"
            )

        filename = args.output / f"{owner}_{dataset}_export"
        probe = requests.head(download_url, allow_redirects=True, timeout=60)
        disposition = probe.headers.get("Content-Disposition", "")
        match = re.search(r'filename[^=]*=["\']?([^"\';]+)', disposition)
        if match:
            filename = args.output / Path(match.group(1)).name
        elif probe.headers.get("Content-Type", "").startswith("application/zip"):
            filename = filename.with_suffix(".zip")
        else:
            filename = filename.with_suffix(".ndjson")

        print(f"Downloading dataset: {owner}/{dataset}")
        download_file(download_url, filename)
        print(f"Saved to: {filename.resolve()}")

        if args.extract:
            if not zipfile.is_zipfile(filename):
                print("The downloaded file is not a ZIP archive; it was not extracted.")
            else:
                extract_dir = args.output / f"{owner}_{dataset}"
                if extract_dir.exists():
                    shutil.rmtree(extract_dir)
                with zipfile.ZipFile(filename, "r") as archive:
                    archive.extractall(extract_dir)
                print(f"Extracted to: {extract_dir.resolve()}")

        return 0
    except Exception as error:
        print(f"Download failed: {error}", file=sys.stderr)
        print(
            "Make sure you are signed in or set ULTRALYTICS_API_KEY to a valid API key.",
            file=sys.stderr,
        )
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())

