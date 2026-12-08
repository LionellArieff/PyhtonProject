"""Real-time person segmentation using MediaPipe ImageSegmenter (Tasks API)."""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class PersonSegmenter:
    """Segments foreground people from the background in video streams."""

    def __init__(self, model_path: str | Path, ema_alpha: float = 0.7) -> None:
        model_bytes = Path(model_path).read_bytes()
        options = vision.ImageSegmenterOptions(
            base_options=python.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self._ema_alpha = float(ema_alpha)
        self._prev_mask: np.ndarray | None = None
        self._last_timestamp_ms = -1

    def segment(
        self,
        rgb_frame: np.ndarray,
        timestamp_ms: int,
        out_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Return a smoothed float32 mask (H, W) in [0.0, 1.0] where 1.0 = person."""
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        in_h, in_w = rgb_frame.shape[:2]
        out_w, out_h = out_size if out_size is not None else (in_w, in_h)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._segmenter.segment_for_video(mp_image, timestamp_ms)

        if not result.confidence_masks:
            return np.zeros((out_h, out_w), dtype=np.float32)

        # Confirmed on selfie_segmenter_landscape: confidence_masks[0] is person probability.
        raw_mask = result.confidence_masks[0].numpy_view().squeeze().astype(np.float32)
        if raw_mask.shape[:2] != (in_h, in_w):
            raw_mask = cv2.resize(raw_mask, (in_w, in_h), interpolation=cv2.INTER_LINEAR)

        smoothed = cv2.GaussianBlur(raw_mask, (7, 7), 0)

        if self._prev_mask is not None and self._prev_mask.shape == smoothed.shape:
            smoothed = self._ema_alpha * smoothed + (1.0 - self._ema_alpha) * self._prev_mask

        smoothed = np.clip(smoothed, 0.0, 1.0).astype(np.float32)
        self._prev_mask = smoothed

        if (out_w, out_h) != (in_w, in_h):
            return cv2.resize(smoothed, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return smoothed

    @staticmethod
    def draw_mask_pip(
        frame: np.ndarray,
        mask: np.ndarray,
        width_ratio: float = 0.18,
        margin: int = 16,
    ) -> None:
        """Draw a bottom-right Picture-in-Picture binary silhouette preview."""
        fh, fw = frame.shape[:2]
        pip_w = max(96, int(fw * width_ratio))
        pip_h = max(54, int(pip_w * fh / max(1, fw)))

        if pip_w + margin * 2 > fw or pip_h + margin * 2 > fh:
            return

        binary_u8 = ((mask >= 0.5).astype(np.uint8)) * 255
        pip_gray = cv2.resize(binary_u8, (pip_w, pip_h), interpolation=cv2.INTER_AREA)
        pip_bgr = cv2.cvtColor(pip_gray, cv2.COLOR_GRAY2BGR)

        x2 = fw - margin
        y2 = fh - margin
        x1 = x2 - pip_w
        y1 = y2 - pip_h

        frame[y1:y2, x1:x2] = pip_bgr
        cv2.rectangle(frame, (x1 - 1, y1 - 1), (x2, y2), (180, 180, 180), 1)

    def close(self) -> None:
        """Release underlying MediaPipe segmenter resources."""
        if self._segmenter is not None:
            self._segmenter.close()
            self._segmenter = None
