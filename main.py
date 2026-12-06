from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from src.config import WINDOW_TITLE
from src.processor import TrafficLightProcessor, DetectionResult
from src.visualizer import TrafficLightVisualizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Traffic Light State Detection System"
    )
    parser.add_argument(
        "--mode",
        choices=["webcam", "image"],
        default="webcam",
        help="Operation mode: 'webcam' for live capture, 'image' for static files.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Path to an image file or directory (only used in image mode).",
    )
    return parser.parse_args()


def process_and_show(
    frame: np.ndarray,
    processor: TrafficLightProcessor,
    visualizer: TrafficLightVisualizer,
) -> None:
    original: np.ndarray = frame.copy()
    result: DetectionResult = processor.process(frame)
    annotated: np.ndarray = visualizer.annotate(frame, result)
    grid: np.ndarray = visualizer.build_diagnostic_grid(original, result.active_mask, annotated)
    cv2.imshow(WINDOW_TITLE, grid)


def run_webcam(
    processor: TrafficLightProcessor,
    visualizer: TrafficLightVisualizer,
) -> None:
    cap: cv2.VideoCapture = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam (device index 0).", file=sys.stderr)
        sys.exit(1)

    try:
        while True:
            ret: bool
            frame: np.ndarray
            ret, frame = cap.read()
            if not ret:
                print("WARNING: Failed to read frame from webcam.", file=sys.stderr)
                break

            process_and_show(frame, processor, visualizer)

            key: int = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # 27 = ESC
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_image(
    source: str | None,
    processor: TrafficLightProcessor,
    visualizer: TrafficLightVisualizer,
) -> None:
    if source is None:
        print(
            "ERROR: --source is required in image mode. "
            "Provide a path to an image file or a directory.",
            file=sys.stderr,
        )
        sys.exit(1)

    source_path: Path = Path(source)

    if source_path.is_file():
        frame: np.ndarray | None = cv2.imread(str(source_path))
        if frame is None:
            print(f"ERROR: Cannot read image: {source_path}", file=sys.stderr)
            sys.exit(1)
        process_and_show(frame, processor, visualizer)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    elif source_path.is_dir():
        image_paths: list[Path] = sorted(
            [
                p
                for ext in ("*.jpg", "*.jpeg", "*.png")
                for p in source_path.glob(ext)
            ]
        )

        if not image_paths:
            print(
                f"ERROR: No .jpg / .jpeg / .png files found in directory: {source_path}",
                file=sys.stderr,
            )
            sys.exit(1)

        for img_path in image_paths:
            img: np.ndarray | None = cv2.imread(str(img_path))
            if img is None:
                print(f"WARNING: Skipping unreadable file: {img_path}", file=sys.stderr)
                continue

            process_and_show(img, processor, visualizer)
            key: int = cv2.waitKey(0) & 0xFF

            if key in (ord("q"), 27):  # q or ESC — quit
                break
            # n or any other key — advance to next image

        cv2.destroyAllWindows()

    else:
        print(
            f"ERROR: Source path does not exist or is not a file/directory: {source_path}",
            file=sys.stderr,
        )
        sys.exit(1)


def main() -> None:
    args: argparse.Namespace = parse_args()

    processor: TrafficLightProcessor = TrafficLightProcessor()
    visualizer: TrafficLightVisualizer = TrafficLightVisualizer()

    if args.mode == "webcam":
        run_webcam(processor, visualizer)
    else:
        run_image(args.source, processor, visualizer)


if __name__ == "__main__":
    main()
