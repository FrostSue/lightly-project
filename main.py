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
        default="image",
        help="Operation mode: 'webcam' for live capture, 'image' for static files.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="assets/",
        help="Path to an image file or directory (only used in image mode).",
    )
    return parser.parse_args()


def process_and_show(
    frame: np.ndarray,
    processor: TrafficLightProcessor,
    visualizer: TrafficLightVisualizer,
    filename: str = "",
) -> None:
    original: np.ndarray = frame.copy()
    result: DetectionResult = processor.process(frame)
    annotated: np.ndarray = visualizer.annotate(frame, result)
    grid: np.ndarray = visualizer.build_diagnostic_grid(
        original, result.active_mask, annotated, filename=filename
    )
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
        process_and_show(frame, processor, visualizer, filename=source_path.name)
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

        index: int = 0
        while True:
            index = max(0, min(index, len(image_paths) - 1))
            img_path: Path = image_paths[index]
            img: np.ndarray | None = cv2.imread(str(img_path))
            if img is None:
                print(f"WARNING: Skipping unreadable file: {img_path}", file=sys.stderr)
                index += 1
                if index >= len(image_paths):
                    break
                continue

            process_and_show(img, processor, visualizer, filename=img_path.name)
            key: int = cv2.waitKey(0) & 0xFF

            if key in (ord("q"), 27):  # Q or ESC — quit
                break
            elif key in (ord("d"), 83):  # D or Right Arrow — next image
                index = min(index + 1, len(image_paths) - 1)
            elif key in (ord("a"), 81):  # A or Left Arrow — previous image
                index = max(index - 1, 0)
            # any other key — stay on current image (do nothing)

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
