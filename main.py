"""Real-time webcam gesture-triggered reaction effects (FaceTime-style)."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from effects import EffectsManager
from gestures import GestureDetector
from models_loader import ensure_models
from segmentation import PersonSegmenter

WINDOW_NAME = "Gesture Reactions (FaceTime Style)"
INFER_MAX_WIDTH = 640
CAPTURES_DIR = Path(__file__).resolve().parent / "captures"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time hand-gesture reaction effects using OpenCV and MediaPipe."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--video", type=str, default=None, help="Optional video file path")
    parser.add_argument("--width", type=int, default=1280, help="Capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Capture height (default: 720)")
    parser.add_argument(
        "--backend",
        choices=("auto", "msmf", "dshow", "any"),
        default="auto",
        help="Camera capture backend on Windows (default: auto)",
    )
    return parser.parse_args()


def _configure_capture(
    cap: cv2.VideoCapture,
    width: int,
    height: int,
    apply_mjpg: bool,
) -> None:
    if apply_mjpg:
        # Set FOURCC and FPS before resolution so DirectShow/MSMF avoid slow uncompressed YUY2.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def _probe_capture(
    camera_idx: int,
    backend_id: int,
    label: str,
    width: int,
    height: int,
    apply_mjpg: bool,
) -> tuple[cv2.VideoCapture | None, bool, float]:
    """Open a capture candidate and warm up up to 8 frames.

    Returns (cap_or_none, has_non_black_frame, avg_read_ms).
    """
    cap = cv2.VideoCapture(camera_idx, backend_id)
    if not cap.isOpened():
        cap.release()
        return None, False, 0.0

    _configure_capture(cap, width, height, apply_mjpg)

    got_any = False
    got_bright = False
    total_read_ms = 0.0
    reads = 0
    for _ in range(8):
        t0 = time.perf_counter()
        ok, frame = cap.read()
        total_read_ms += (time.perf_counter() - t0) * 1000.0
        if not ok or frame is None:
            continue
        got_any = True
        reads += 1
        if int(frame.max()) > 5:
            got_bright = True
            break

    if not got_any:
        cap.release()
        return None, False, 0.0

    avg_ms = total_read_ms / max(1, reads)
    print(f"[camera] Probed {label}: non_black={got_bright}, warmup_read={avg_ms:.1f} ms")
    return cap, got_bright, avg_ms


def _backend_candidates(backend_arg: str) -> list[tuple[int, str, bool]]:
    if not sys.platform.startswith("win"):
        return [(cv2.CAP_ANY, "ANY", True), (cv2.CAP_ANY, "ANY-default", False)]

    if backend_arg == "msmf":
        return [(cv2.CAP_MSMF, "MSMF", True), (cv2.CAP_MSMF, "MSMF-default", False)]
    if backend_arg == "dshow":
        return [(cv2.CAP_DSHOW, "DSHOW-MJPG", True), (cv2.CAP_DSHOW, "DSHOW-default", False)]
    if backend_arg == "any":
        return [(cv2.CAP_ANY, "ANY", False)]

    return [
        (cv2.CAP_MSMF, "MSMF", True),
        (cv2.CAP_MSMF, "MSMF-default", False),
        (cv2.CAP_DSHOW, "DSHOW-MJPG", True),
        (cv2.CAP_ANY, "ANY", False),
    ]


def open_capture(args: argparse.Namespace) -> tuple[cv2.VideoCapture, bool]:
    if args.video:
        cap = cv2.VideoCapture(args.video)
        return cap, False

    fallback_cap: cv2.VideoCapture | None = None
    fallback_label = ""
    selected_cap: cv2.VideoCapture | None = None
    selected_label = ""

    for backend_id, label, apply_mjpg in _backend_candidates(args.backend):
        cap, is_bright, _ = _probe_capture(
            args.camera,
            backend_id,
            label,
            args.width,
            args.height,
            apply_mjpg,
        )
        if cap is None:
            continue
        if is_bright:
            if fallback_cap is not None:
                fallback_cap.release()
                fallback_cap = None
            selected_cap = cap
            selected_label = label
            break
        if fallback_cap is None:
            fallback_cap = cap
            fallback_label = label
        else:
            cap.release()

    if selected_cap is None:
        if fallback_cap is not None:
            selected_cap = fallback_cap
            selected_label = fallback_label + " (black frames)"
        else:
            return cv2.VideoCapture(), True

    actual_w = int(selected_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(selected_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_fps = selected_cap.get(cv2.CAP_PROP_FPS)
    print(
        f"[camera] Selected {selected_label}: {actual_w}x{actual_h} @ {reported_fps:.1f} FPS"
    )
    return selected_cap, True


def save_screenshot(frame: np.ndarray, output_dir: Path = CAPTURES_DIR) -> Path:
    """Save a PNG screenshot of the current frame and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    out_path = output_dir / f"reaction_{stamp}.png"
    if not cv2.imwrite(str(out_path), frame):
        raise RuntimeError(f"Failed to write screenshot to {out_path}")
    return out_path


class VideoRecorder:
    """Lightweight MP4 video recorder using OpenCV VideoWriter."""

    def __init__(self) -> None:
        self._writer: cv2.VideoWriter | None = None
        self._path: Path | None = None
        self._started_at: float = 0.0

    @property
    def is_recording(self) -> bool:
        return self._writer is not None

    def elapsed_seconds(self) -> float:
        if not self.is_recording:
            return 0.0
        return max(0.0, time.perf_counter() - self._started_at)

    def start(
        self,
        frame_w: int,
        frame_h: int,
        fps: float = 25.0,
        output_dir: Path = CAPTURES_DIR,
    ) -> Path:
        if self.is_recording:
            self.stop()
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = output_dir / f"recording_{stamp}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, max(10.0, float(fps)), (frame_w, frame_h))
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"Failed to open VideoWriter for {out_path}")
        self._writer = writer
        self._path = out_path
        self._started_at = time.perf_counter()
        return out_path

    def write(self, frame: np.ndarray) -> None:
        if self._writer is not None:
            self._writer.write(frame)

    def stop(self) -> Path | None:
        if self._writer is None:
            return None
        self._writer.release()
        self._writer = None
        saved = self._path
        self._path = None
        return saved


def draw_recording_badge(frame: cv2.typing.MatLike, elapsed_s: float) -> None:
    """Draw a pulsing red REC MM:SS pill in the top-right corner."""
    fw = frame.shape[1]
    mins, secs = divmod(int(elapsed_s), 60)
    label = f"REC {mins:02d}:{secs:02d}"
    box_w = 128
    x2 = fw - 14
    x1 = max(10, x2 - box_w)
    y1, y2 = 14, 46

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (24, 24, 30), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0, dst=frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 70, 230), 1)

    pulse_on = int(elapsed_s * 2.0) % 2 == 0
    dot_color = (60, 60, 255) if pulse_on else (40, 40, 150)
    cv2.circle(frame, (x1 + 18, (y1 + y2) // 2), 6, dot_color, -1, cv2.LINE_AA)
    cv2.putText(frame, label, (x1 + 32, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 245), 1, cv2.LINE_AA)


def draw_hud(
    frame: cv2.typing.MatLike,
    fps: float,
    gesture_label: str,
    active_effects: list[str],
    show_hands: bool,
    show_mask: bool,
    status_message: str = "",
) -> None:
    """Draw a clean, compact top-left status HUD and hotkey guide."""
    effect_text = ", ".join(active_effects) if active_effects else "None"
    gesture_text = gesture_label if gesture_label else "Waiting for gesture..."

    lines = [
        f"FPS: {fps:4.1f}  |  Effects: {effect_text}",
        f"Gesture: {gesture_text}",
        "[1] Rain [2] Hearts [3] Fireworks [4] Lasers [5] Balloons [6] Confetti [7] Snow [8] Sparkles [9] Matrix",
        f"[S] Shot  [R] Rec  [C] Clear  [H] Hands:{'ON' if show_hands else 'OFF'}  [M] Mask:{'ON' if show_mask else 'OFF'}  [Q] Quit",
    ]

    box_h = 128 if status_message else 108
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (min(frame.shape[1] - 10, 820), box_h), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.58, frame, 0.42, 0.0, dst=frame)

    cv2.putText(frame, lines[0], (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 255, 170), 1, cv2.LINE_AA)
    cv2.putText(frame, lines[1], (20, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 225, 130), 1, cv2.LINE_AA)
    cv2.putText(frame, lines[2], (20, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (215, 215, 225), 1, cv2.LINE_AA)
    cv2.putText(frame, lines[3], (20, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (195, 210, 225), 1, cv2.LINE_AA)
    if status_message:
        cv2.putText(frame, status_message, (20, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (130, 245, 255), 1, cv2.LINE_AA)


def draw_black_frame_warning(frame: cv2.typing.MatLike) -> None:
    """Display actionable guidance when the webcam outputs only black frames."""
    fh, fw = frame.shape[:2]
    box_w = min(fw - 40, 720)
    box_h = 165
    x1 = (fw - box_w) // 2
    y1 = (fh - box_h) // 2
    x2 = x1 + box_w
    y2 = y1 + box_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (25, 20, 45), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0.0, dst=frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 140, 255), 2)

    lines = [
        ("Kamera terbuka tapi gambar hitam (black frames):", (80, 190, 255), 0.62),
        ("1. Cek penutup kamera fisik (slider di atas layar laptop)", (235, 235, 240), 0.48),
        ("2. Cek tombol privasi kamera (Fn + F8 / Lenovo Vantage)", (235, 235, 240), 0.48),
        ("3. Windows Settings -> Privacy & security -> Camera (izinkan desktop apps)", (235, 235, 240), 0.46),
        ("4. Atau coba: python main.py --backend dshow --width 640 --height 480", (170, 245, 180), 0.46),
    ]
    for idx, (text, color, scale) in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (x1 + 18, y1 + 34 + idx * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            1,
            cv2.LINE_AA,
        )


def _prepare_inference_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR frame to RGB and downscale to INFER_MAX_WIDTH for faster MediaPipe."""
    fh, fw = frame_bgr.shape[:2]
    if fw > INFER_MAX_WIDTH:
        infer_h = max(1, int(fh * INFER_MAX_WIDTH / fw))
        small_bgr = cv2.resize(frame_bgr, (INFER_MAX_WIDTH, infer_h), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def main() -> int:
    args = parse_args()
    hand_model_path, seg_model_path = ensure_models()

    segmenter = PersonSegmenter(seg_model_path)
    detector = GestureDetector(hand_model_path)
    effects = EffectsManager()

    cap, is_webcam = open_capture(args)
    if not cap.isOpened():
        print(f"Error: Unable to open {'video ' + args.video if args.video else f'camera {args.camera}'}.")
        segmenter.close()
        detector.close()
        return 1

    show_hands = True
    show_mask = True
    first_frame = True
    prev_time = time.perf_counter()
    start_time = prev_time
    fps = 0.0
    black_streak = 0
    recorder = VideoRecorder()
    toast_text = ""
    toast_until = 0.0
    flash_until = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if not is_webcam:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            if is_webcam:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            if first_frame:
                prev_time = now
                start_time = now
                dt = 1.0 / 30.0
                first_frame = False
            else:
                dt = now - prev_time
                prev_time = now
                inst_fps = 1.0 / max(dt, 1e-4)
                fps = inst_fps if fps == 0.0 else (0.9 * fps + 0.1 * inst_fps)

            timestamp_ms = int((now - start_time) * 1000.0)
            fh, fw = frame.shape[:2]

            if is_webcam and int(frame.max()) <= 5:
                black_streak += 1
            else:
                black_streak = 0

            infer_rgb = _prepare_inference_rgb(frame)
            person_mask = segmenter.segment(infer_rgb, timestamp_ms, out_size=(fw, fh))
            detection = detector.detect(infer_rgb, timestamp_ms, fw, fh)

            for event in detection.triggered_events:
                if event == "hearts":
                    effects.trigger("hearts", detection.heart_centers)
                else:
                    effects.trigger(event)

            effects.update(dt, fw, fh)
            output = effects.render(frame, person_mask)

            if show_hands and detection.hand_landmarks:
                detector.draw_landmarks(output, detection.hand_landmarks)

            if recorder.is_recording:
                recorder.write(output)

            if show_mask:
                segmenter.draw_mask_pip(output, person_mask)

            if black_streak > 15:
                draw_black_frame_warning(output)

            if now < flash_until:
                cv2.add(output, (60, 60, 60, 0), dst=output)

            active_toast = toast_text if now < toast_until else ""
            draw_hud(
                output,
                fps=fps,
                gesture_label=detection.active_gesture_label,
                active_effects=effects.active_effect_names(),
                show_hands=show_hands,
                show_mask=show_mask,
                status_message=active_toast,
            )

            if recorder.is_recording:
                draw_recording_badge(output, recorder.elapsed_seconds())

            cv2.imshow(WINDOW_NAME, output)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord("1"):
                effects.trigger("rain")
            elif key == ord("2"):
                effects.trigger("hearts", [(fw // 2, int(fh * 0.55))])
            elif key == ord("3"):
                effects.trigger("fireworks")
            elif key == ord("4"):
                effects.trigger("lasers")
            elif key == ord("5"):
                effects.trigger("balloons")
            elif key == ord("6"):
                effects.trigger("confetti")
            elif key == ord("7"):
                effects.trigger("snow")
            elif key == ord("8"):
                effects.trigger("sparkles")
            elif key == ord("9"):
                effects.trigger("matrix")
            elif key in (ord("s"), ord("S")):
                saved_path = save_screenshot(output)
                toast_text = f"Saved screenshot: {saved_path.name}"
                toast_until = now + 2.5
                flash_until = now + 0.12
                print(f"[capture] {toast_text}")
            elif key in (ord("r"), ord("R")):
                if recorder.is_recording:
                    rec_path = recorder.stop()
                    toast_text = f"Saved recording: {rec_path.name}" if rec_path else "Recording stopped"
                else:
                    rec_fps = fps if fps >= 10.0 else 25.0
                    rec_path = recorder.start(fw, fh, fps=rec_fps)
                    toast_text = f"Recording started: {rec_path.name}"
                toast_until = now + 2.5
                print(f"[capture] {toast_text}")
            elif key in (ord("c"), ord("C")):
                effects.clear()
            elif key in (ord("h"), ord("H")):
                show_hands = not show_hands
            elif key in (ord("m"), ord("M")):
                show_mask = not show_mask
    finally:
        recorder.stop()
        cap.release()
        segmenter.close()
        detector.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
