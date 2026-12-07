from __future__ import annotations

import numpy as np
import cv2

from .config import BBOX_COLORS, FONT_SCALE, FONT_THICKNESS, WINDOW_TITLE
from .processor import DetectionResult


class TrafficLightVisualizer:
    def annotate(self, frame: np.ndarray, result: DetectionResult) -> np.ndarray:
        output: np.ndarray = frame.copy()
        color: tuple[int, int, int] = BBOX_COLORS[result.state]

        if result.bbox is not None:
            x, y, w, h = result.bbox
            cv2.rectangle(output, (x, y), (x + w, y + h), color, FONT_THICKNESS)
            text_x: int = x
            text_y: int = max(y - 10, 20)
        else:
            text_x = 10
            text_y = 30

        cv2.putText(
            output,
            result.label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            color,
            FONT_THICKNESS,
        )

        height: int = output.shape[0]
        telemetry_lines: list[str] = [
            f"R:{result.pixel_counts.get('RED', 0)}",
            f"Y:{result.pixel_counts.get('YELLOW', 0)}",
            f"G:{result.pixel_counts.get('GREEN', 0)}",
        ]
        small_scale: float = 0.5
        small_thickness: int = 1
        line_height: int = 18

        for i, line in enumerate(telemetry_lines):
            ly: int = height - (len(telemetry_lines) - i) * line_height
            cv2.putText(
                output,
                line,
                (10, ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                small_scale,
                (255, 255, 255),
                small_thickness,
            )

        return output

    def build_diagnostic_grid(
        self,
        original: np.ndarray,
        mask: np.ndarray,
        annotated: np.ndarray,
        filename: str = "",
    ) -> np.ndarray:
        target_h: int = original.shape[0]

        def resize_to_height(img: np.ndarray) -> np.ndarray:
            h, w = img.shape[:2]
            if h == target_h:
                return img
            scale: float = target_h / h
            new_w: int = int(w * scale)
            return cv2.resize(img, (new_w, target_h))

        orig_resized: np.ndarray = resize_to_height(original)
        # convert single-channel grayscale mask to BGR so all panels share the same depth
        mask_bgr: np.ndarray = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        mask_resized: np.ndarray = resize_to_height(mask_bgr)
        ann_resized: np.ndarray = resize_to_height(annotated)

        # stack the three panels side by side into one wide composite
        composite: np.ndarray = np.hstack([orig_resized, mask_resized, ann_resized])

        panel_widths: list[int] = [
            orig_resized.shape[1],
            mask_resized.shape[1],
            ann_resized.shape[1],
        ]
        labels: list[str] = ["Original", "Mask", "Detection"]
        label_y: int = 20
        x_offset: int = 0

        for label, pw in zip(labels, panel_widths):
            cv2.putText(
                composite,
                label,
                (x_offset + 5, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE,
                (255, 255, 255),
                FONT_THICKNESS,
            )
            x_offset += pw

        footer_h: int = 28
        footer: np.ndarray = np.full(
            (footer_h, composite.shape[1], 3), (40, 40, 40), dtype=np.uint8
        )
        hint_text: str = "[A] Prev  [D] Next  [Q] Quit"
        hint_size = cv2.getTextSize(
            hint_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        )[0]
        hint_x: int = composite.shape[1] - hint_size[0] - 8
        footer_text_y: int = (footer_h + hint_size[1]) // 2

        if filename:
            cv2.putText(
                footer,
                filename,
                (8, footer_text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 200, 200),
                1,
            )

        cv2.putText(
            footer,
            hint_text,
            (hint_x, footer_text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
        )

        return np.vstack([composite, footer])
