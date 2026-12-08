"""Hand landmark and gesture detection using MediaPipe HandLandmarker (Tasks API)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Standard 21-point MediaPipe hand skeleton connections.
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky & palm base
)

FINGERTIP_IDS = {4, 8, 12, 16, 20}


@dataclass
class DetectionResult:
    """Per-frame hand detection and debounced reaction trigger output."""

    hand_landmarks: list[list[Any]] = field(default_factory=list)
    triggered_events: list[str] = field(default_factory=list)
    heart_centers: list[tuple[int, int]] = field(default_factory=list)
    active_gesture_label: str = ""


def _dist2d(a: Any, b: Any) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _hand_scale(lm: list[Any]) -> float:
    """Reference scale of a hand (wrist to middle MCP), clamped for safety."""
    return max(0.04, _dist2d(lm[0], lm[9]))


def _is_finger_extended(lm: list[Any], tip: int, pip: int, mcp: int) -> bool:
    wrist = lm[0]
    tip_d = _dist2d(lm[tip], wrist)
    pip_d = _dist2d(lm[pip], wrist)
    mcp_d = _dist2d(lm[mcp], wrist)
    return tip_d > pip_d * 1.08 and pip_d > mcp_d * 0.95 and lm[tip].y < lm[pip].y


def _is_finger_curled(lm: list[Any], tip: int, pip: int, mcp: int) -> bool:
    wrist = lm[0]
    tip_d = _dist2d(lm[tip], wrist)
    pip_d = _dist2d(lm[pip], wrist)
    mcp_d = _dist2d(lm[mcp], wrist)
    return tip_d < pip_d * 1.03 or tip_d < mcp_d * 1.15


def _is_thumbs_up(lm: list[Any]) -> bool:
    thumb_up = (
        lm[4].y < lm[3].y < lm[2].y
        and lm[4].y < lm[5].y - 0.03
        and _dist2d(lm[4], lm[5]) > _hand_scale(lm) * 0.45
    )
    others_curled = (
        _is_finger_curled(lm, 8, 6, 5)
        and _is_finger_curled(lm, 12, 10, 9)
        and _is_finger_curled(lm, 16, 14, 13)
        and _is_finger_curled(lm, 20, 18, 17)
    )
    return thumb_up and others_curled


def _is_thumbs_down(lm: list[Any]) -> bool:
    thumb_down = (
        lm[4].y > lm[3].y > lm[2].y
        and lm[4].y > lm[5].y + 0.03
        and _dist2d(lm[4], lm[5]) > _hand_scale(lm) * 0.45
    )
    others_curled = (
        _is_finger_curled(lm, 8, 6, 5)
        and _is_finger_curled(lm, 12, 10, 9)
        and _is_finger_curled(lm, 16, 14, 13)
        and _is_finger_curled(lm, 20, 18, 17)
    )
    return thumb_down and others_curled


def _is_rock_on(lm: list[Any]) -> bool:
    index_up = _is_finger_extended(lm, 8, 6, 5)
    pinky_up = _is_finger_extended(lm, 20, 18, 17)
    middle_curled = _is_finger_curled(lm, 12, 10, 9) or lm[12].y > lm[10].y
    ring_curled = _is_finger_curled(lm, 16, 14, 13) or lm[16].y > lm[14].y
    return index_up and pinky_up and middle_curled and ring_curled


def _is_peace_sign(lm: list[Any]) -> bool:
    index_up = _is_finger_extended(lm, 8, 6, 5)
    middle_up = _is_finger_extended(lm, 12, 10, 9)
    ring_curled = _is_finger_curled(lm, 16, 14, 13) or lm[16].y > lm[14].y
    pinky_curled = _is_finger_curled(lm, 20, 18, 17) or lm[20].y > lm[18].y
    spread = _dist2d(lm[8], lm[12]) > _hand_scale(lm) * 0.16
    return index_up and middle_up and ring_curled and pinky_curled and spread


def _is_open_palm(lm: list[Any]) -> bool:
    all_four_up = (
        _is_finger_extended(lm, 8, 6, 5)
        and _is_finger_extended(lm, 12, 10, 9)
        and _is_finger_extended(lm, 16, 14, 13)
        and _is_finger_extended(lm, 20, 18, 17)
    )
    thumb_spread = _dist2d(lm[4], lm[5]) > _hand_scale(lm) * 0.32
    return all_four_up and thumb_spread


def _is_ok_sign(lm: list[Any]) -> bool:
    pinch = _dist2d(lm[4], lm[8]) < _hand_scale(lm) * 0.42
    three_up = (
        _is_finger_extended(lm, 12, 10, 9)
        and _is_finger_extended(lm, 16, 14, 13)
        and _is_finger_extended(lm, 20, 18, 17)
    )
    return pinch and three_up


def _is_pointing_up(lm: list[Any]) -> bool:
    index_up = _is_finger_extended(lm, 8, 6, 5)
    others_curled = (
        (_is_finger_curled(lm, 12, 10, 9) or lm[12].y > lm[10].y)
        and (_is_finger_curled(lm, 16, 14, 13) or lm[16].y > lm[14].y)
        and (_is_finger_curled(lm, 20, 18, 17) or lm[20].y > lm[18].y)
    )
    thumb_tucked = lm[4].y >= lm[5].y - 0.02 or _dist2d(lm[4], lm[5]) < _hand_scale(lm) * 0.65
    return index_up and others_curled and thumb_tucked


def _detect_heart_pairs(
    hands: list[list[Any]],
    frame_w: int,
    frame_h: int,
) -> tuple[list[tuple[int, int]], set[int]]:
    """Detect pairs of hands forming a heart and return their pixel centers."""
    n = len(hands)
    if n < 2:
        return [], set()

    candidates: list[tuple[float, int, int, tuple[int, int]]] = []
    for i in range(n):
        for j in range(i + 1, n):
            h1, h2 = hands[i], hands[j]
            avg_scale = 0.5 * (_hand_scale(h1) + _hand_scale(h2))
            scale_factor = max(0.75, min(1.8, avg_scale / 0.14))

            thumb_dist = _dist2d(h1[4], h2[4])
            index_dist = _dist2d(h1[8], h2[8])
            middle_dist = _dist2d(h1[12], h2[12])
            top_dist = min(index_dist, middle_dist)

            if thumb_dist > 0.13 * scale_factor or top_dist > 0.14 * scale_factor:
                continue

            top_id = 8 if index_dist <= middle_dist else 12
            avg_thumb_y = 0.5 * (h1[4].y + h2[4].y)
            avg_top_y = 0.5 * (h1[top_id].y + h2[top_id].y)
            if avg_top_y >= avg_thumb_y - 0.03:
                continue

            wrist_sep = abs(h1[0].x - h2[0].x)
            if wrist_sep <= 0.08:
                continue

            cx_norm = 0.25 * (h1[4].x + h2[4].x + h1[top_id].x + h2[top_id].x)
            cy_norm = 0.25 * (h1[4].y + h2[4].y + h1[top_id].y + h2[top_id].y)
            cx = int(np.clip(cx_norm * frame_w, 0, frame_w - 1))
            cy = int(np.clip(cy_norm * frame_h, 0, frame_h - 1))
            candidates.append((thumb_dist + top_dist, i, j, (cx, cy)))

    candidates.sort(key=lambda item: item[0])
    used: set[int] = set()
    centers: list[tuple[int, int]] = []
    for _, i, j, center in candidates:
        if i not in used and j not in used:
            used.add(i)
            used.add(j)
            centers.append(center)

    return centers, used


class GestureDetector:
    """Detects FaceTime-style hand gestures with hold debouncing."""

    def __init__(
        self,
        model_path: str | Path,
        hold_seconds: float = 0.25,
        retrigger_seconds: float = 0.45,
    ) -> None:
        model_bytes = Path(model_path).read_bytes()
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=4,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._hold_seconds = hold_seconds
        self._retrigger_seconds = retrigger_seconds
        self._last_timestamp_ms = -1

        self._hold_start: dict[str, float] = {}
        self._last_trigger: dict[str, float] = {}

    def _update_debounce(self, gesture_key: str, active: bool, now_s: float) -> bool:
        if not active:
            self._hold_start.pop(gesture_key, None)
            return False

        start = self._hold_start.setdefault(gesture_key, now_s)
        if now_s - start < self._hold_seconds:
            return False

        last = self._last_trigger.get(gesture_key, -1e9)
        if now_s - last >= self._retrigger_seconds:
            self._last_trigger[gesture_key] = now_s
            return True
        return False

    def detect(
        self,
        rgb_frame: np.ndarray,
        timestamp_ms: int,
        frame_w: int,
        frame_h: int,
    ) -> DetectionResult:
        """Detect hands and return debounced gesture events for this frame."""
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        now_s = timestamp_ms / 1000.0

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        mp_result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        hands = list(mp_result.hand_landmarks or [])

        heart_centers, heart_indices = _detect_heart_pairs(hands, frame_w, frame_h)

        thumbs_up_count = 0
        thumbs_down_count = 0
        rock_on_count = 0
        peace_count = 0
        open_palm_count = 0
        ok_sign_count = 0
        pointing_up_count = 0

        for idx, lm in enumerate(hands):
            if idx in heart_indices:
                continue
            if _is_thumbs_up(lm):
                thumbs_up_count += 1
            elif _is_thumbs_down(lm):
                thumbs_down_count += 1
            elif _is_ok_sign(lm):
                ok_sign_count += 1
            elif _is_rock_on(lm):
                rock_on_count += 1
            elif _is_peace_sign(lm):
                peace_count += 1
            elif _is_pointing_up(lm):
                pointing_up_count += 1
            elif _is_open_palm(lm):
                open_palm_count += 1

        states = {
            "rain": thumbs_down_count >= 2,
            "hearts": len(heart_centers) >= 1,
            "fireworks": thumbs_up_count >= 2,
            "lasers": rock_on_count >= 2,
            "balloons": peace_count == 1,
            "confetti": peace_count >= 2,
            "snow": open_palm_count >= 2,
            "sparkles": ok_sign_count >= 1,
            "matrix": pointing_up_count >= 2,
        }

        triggered: list[str] = []
        for name, is_active in states.items():
            if self._update_debounce(name, is_active, now_s):
                triggered.append(name)

        labels: list[str] = []
        if states["rain"]:
            labels.append(f"Thumbs Down x{thumbs_down_count}")
        elif thumbs_down_count == 1:
            labels.append("Thumbs Down (1/2)")

        if states["hearts"]:
            suffix = f" x{len(heart_centers)}" if len(heart_centers) > 1 else ""
            labels.append(f"Heart Hands{suffix}")

        if states["fireworks"]:
            labels.append(f"Thumbs Up x{thumbs_up_count}")
        elif thumbs_up_count == 1:
            labels.append("Thumbs Up (1/2)")

        if states["lasers"]:
            labels.append(f"Rock On x{rock_on_count}")
        elif rock_on_count == 1:
            labels.append("Rock On (1/2)")

        if states["balloons"]:
            labels.append("Peace Sign")
        elif states["confetti"]:
            labels.append(f"Double Peace x{peace_count}")

        if states["snow"]:
            labels.append(f"Open Palms x{open_palm_count}")
        elif open_palm_count == 1:
            labels.append("Open Palm (1/2)")

        if states["sparkles"]:
            suffix = f" x{ok_sign_count}" if ok_sign_count > 1 else ""
            labels.append(f"OK Sign{suffix}")

        if states["matrix"]:
            labels.append(f"Point Up x{pointing_up_count}")
        elif pointing_up_count == 1:
            labels.append("Point Up (1/2)")

        return DetectionResult(
            hand_landmarks=hands,
            triggered_events=triggered,
            heart_centers=heart_centers,
            active_gesture_label=" | ".join(labels),
        )

    @staticmethod
    def draw_landmarks(frame: np.ndarray, hand_landmarks: list[list[Any]]) -> None:
        """Draw crisp green/cyan skeleton connections and colored joints."""
        if not hand_landmarks:
            return

        h, w = frame.shape[:2]
        for lm in hand_landmarks:
            pts = [
                (int(np.clip(p.x * w, 0, w - 1)), int(np.clip(p.y * h, 0, h - 1)))
                for p in lm
            ]
            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(frame, pts[start_idx], pts[end_idx], (80, 235, 130), 2, cv2.LINE_AA)

            for idx, pt in enumerate(pts):
                if idx == 0:
                    color = (255, 210, 70)
                elif idx in FINGERTIP_IDS:
                    color = (90, 255, 255)
                else:
                    color = (70, 200, 255)
                cv2.circle(frame, pt, 4, color, -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 4, (20, 40, 20), 1, cv2.LINE_AA)

    def close(self) -> None:
        """Release underlying MediaPipe hand landmarker resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
