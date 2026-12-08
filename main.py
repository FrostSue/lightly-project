from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from src.config import WINDOW_TITLE, MAX_DISPLAY_WIDTH
from src.processor import TrafficLightProcessor, DetectionResult
from src.visualizer import TrafficLightVisualizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Traffic Light State Detection System"
    )
    parser.add_argument(
        "--mode",
        choices=["webcam", "image", "video"],
        default="image",
        help="Operation mode: 'webcam' for live camera, 'video' for a video file, 'image' for static files.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="assets/",
        help="Image directory/file (image mode), or video file path (video mode).",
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
    # scale down to MAX_DISPLAY_WIDTH if the grid is wider than the threshold
    if grid.shape[1] > MAX_DISPLAY_WIDTH:
        scale: float = MAX_DISPLAY_WIDTH / grid.shape[1]
        grid = cv2.resize(grid, (MAX_DISPLAY_WIDTH, int(grid.shape[0] * scale)))
    cv2.imshow(WINDOW_TITLE, grid)


def run_live(
    source: int | str,
    processor: TrafficLightProcessor,
    visualizer: TrafficLightVisualizer,
) -> None:
    cap: cv2.VideoCapture = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Cannot open source: {source}", file=sys.stderr)
        sys.exit(1)

    is_video_file: bool = isinstance(source, str)
    label: str = Path(source).name if is_video_file else "webcam"

    try:
        while True:
            ret: bool
            frame: np.ndarray
            ret, frame = cap.read()
            if not ret:
                # end of video file — loop back to start, or exit on webcam failure
                if is_video_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            process_and_show(frame, processor, visualizer, filename=label)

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
        run_live(0, processor, visualizer)
    elif args.mode == "video":
        if not args.source or not Path(args.source).is_file():
            print("ERROR: --source must be a valid video file path in video mode.", file=sys.stderr)
            sys.exit(1)
        run_live(args.source, processor, visualizer)
    else:
        run_image(args.source, processor, visualizer)


if __name__ == "__main__":
    main()
