from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import (
    BBOX_COLORS,
    GREEN_LOWER,
    GREEN_UPPER,
    MAX_CONTOUR_FRACTION,
    MIN_CIRCULARITY,
    MIN_PIXEL_AREA,
    MORPH_KERNEL,
    MORPH_KERNEL_CLOSE,
    RED_LOWER_1,
    RED_LOWER_2,
    RED_UPPER_1,
    RED_UPPER_2,
    STATE_LABELS,
    YELLOW_LOWER,
    YELLOW_UPPER,
)


@dataclass
class DetectionResult:
    state: str
    label: str
    active_mask: np.ndarray
    bbox: tuple[int, int, int, int] | None
    pixel_counts: dict[str, int]


class TrafficLightProcessor:
    def process(self, frame: np.ndarray) -> DetectionResult:
        # decouple chroma from brightness
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # red wraps around 0°/360° in Hue
        red_mask: np.ndarray = cv2.bitwise_or(
            cv2.inRange(hsv, RED_LOWER_1, RED_UPPER_1),
            cv2.inRange(hsv, RED_LOWER_2, RED_UPPER_2),
        )

        yellow_mask: np.ndarray = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
        green_mask: np.ndarray = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)

        # closing fills gaps from real-world grid/crosshatch lens patterns before opening
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, MORPH_KERNEL_CLOSE)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, MORPH_KERNEL_CLOSE)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, MORPH_KERNEL_CLOSE)
        # opening removes isolated noise pixels
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, MORPH_KERNEL)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, MORPH_KERNEL)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, MORPH_KERNEL)

        pixel_counts: dict[str, int] = {
            "RED": cv2.countNonZero(red_mask),
            "YELLOW": cv2.countNonZero(yellow_mask),
            "GREEN": cv2.countNonZero(green_mask),
        }

        masks: dict[str, np.ndarray] = {
            "RED": red_mask,
            "YELLOW": yellow_mask,
            "GREEN": green_mask,
        }

        winning_state: str = "NONE"
        for candidate in ("RED", "YELLOW", "GREEN"):
            if pixel_counts[candidate] >= MIN_PIXEL_AREA:
                if (
                    winning_state == "NONE"
                    or pixel_counts[candidate] > pixel_counts[winning_state]
                ):
                    winning_state = candidate

        active_mask: np.ndarray
        bbox: tuple[int, int, int, int] | None

        if winning_state == "NONE":
            active_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            bbox = None
        else:
            active_mask = masks[winning_state]
            contours, _ = cv2.findContours(
                active_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            # first pass: contour-based — reject background blobs by size and circularity
            frame_area: float = float(frame.shape[0] * frame.shape[1])
            max_area: float = MAX_CONTOUR_FRACTION * frame_area
            best = None
            best_score = -1.0
            for c in contours:
                area = cv2.contourArea(c)
                if area < MIN_PIXEL_AREA or area > max_area:
                    continue
                perimeter = cv2.arcLength(c, True)
                if perimeter == 0:
                    continue
                circularity: float = (4 * 3.14159 * area) / (perimeter * perimeter)
                if circularity >= MIN_CIRCULARITY and circularity > best_score:
                    best_score = circularity
                    best = c

            if best is not None:
                bbox = cv2.boundingRect(best)
            else:
                # second pass: HoughCircles on a half-resolution grayscale.
                # Downscaling to 50 % cuts HoughCircles cost by ~4x while still
                # detecting lens-sized circles whose radius is ≥ 8 px at half scale.
                _HOUGH_SCALE = 0.5
                h, w = frame.shape[:2]
                min_r = 15
                max_r = int(min(h, w) * 0.22)
                gray: np.ndarray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray_small = cv2.resize(gray, None, fx=_HOUGH_SCALE, fy=_HOUGH_SCALE,
                                        interpolation=cv2.INTER_LINEAR)
                gray_small = cv2.GaussianBlur(gray_small, (5, 5), 1)
                min_r_s = max(8, int(min_r * _HOUGH_SCALE))
                max_r_s = int(max_r * _HOUGH_SCALE)
                circles = cv2.HoughCircles(
                    gray_small,
                    cv2.HOUGH_GRADIENT,
                    dp=1,
                    minDist=min_r_s * 2,
                    param1=80,
                    param2=18,
                    minRadius=min_r_s,
                    maxRadius=max_r_s,
                )
                bbox = None
                if circles is not None:
                    best_overlap = 0.0
                    inv_scale = 1.0 / _HOUGH_SCALE
                    for c in np.round(circles[0]).astype(int):
                        # scale coordinates back to full resolution
                        cx_c = int(c[0] * inv_scale)
                        cy_c = int(c[1] * inv_scale)
                        r_c = int(c[2] * inv_scale)
                        probe: np.ndarray = np.zeros((h, w), dtype=np.uint8)
                        cv2.circle(probe, (cx_c, cy_c), r_c, 255, -1)
                        overlap = cv2.countNonZero(cv2.bitwise_and(probe, active_mask))
                        circle_area = 3.14159 * r_c * r_c
                        ratio: float = overlap / circle_area if circle_area > 0 else 0.0
                        if ratio > best_overlap:
                            best_overlap = ratio
                            bbox = (cx_c - r_c, cy_c - r_c, r_c * 2, r_c * 2)
                    if best_overlap < 0.20:  # less than 20 % overlap — not a real lens
                        bbox = None

        return DetectionResult(
            state=winning_state,
            label=STATE_LABELS[winning_state],
            active_mask=active_mask,
            bbox=bbox,
            pixel_counts=pixel_counts,
        )
