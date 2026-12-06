from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import (
    BBOX_COLORS,
    GREEN_LOWER,
    GREEN_UPPER,
    MIN_PIXEL_AREA,
    MORPH_KERNEL,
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
            largest = max(contours, key=cv2.contourArea)
            bbox = cv2.boundingRect(largest)

        return DetectionResult(
            state=winning_state,
            label=STATE_LABELS[winning_state],
            active_mask=active_mask,
            bbox=bbox,
            pixel_counts=pixel_counts,
        )
