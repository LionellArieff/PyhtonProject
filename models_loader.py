"""Download and verify MediaPipe Task model bundles."""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"

HAND_LANDMARKER_FILENAME = "hand_landmarker.task"
SELFIE_SEGMENTER_FILENAME = "selfie_segmenter_landscape.tflite"

HAND_LANDMARKER_URLS = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
)

SELFIE_SEGMENTER_URLS = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite",
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
)

MIN_MODEL_SIZE_BYTES = 10 * 1024


def _is_valid_model(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > MIN_MODEL_SIZE_BYTES


def _download_from_candidates(urls: tuple[str, ...], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    last_error: Exception | None = None

    for url in urls:
        try:
            print(f"[models] Downloading {dest.name} from {url} ...")
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Python-Gesture-Reactions/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) <= MIN_MODEL_SIZE_BYTES:
                raise RuntimeError(
                    f"Downloaded file too small ({len(data)} bytes) from {url}"
                )
            tmp_path.write_bytes(data)
            tmp_path.replace(dest)
            print(f"[models] Saved {dest.name} ({len(data):,} bytes)")
            return
        except (urllib.error.URLError, OSError, RuntimeError) as exc:
            last_error = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    raise RuntimeError(f"Failed to download {dest.name}: {last_error}")


def ensure_models() -> tuple[Path, Path]:
    """Ensure both MediaPipe model files exist locally and return their paths."""
    hand_path = MODELS_DIR / HAND_LANDMARKER_FILENAME
    seg_path = MODELS_DIR / SELFIE_SEGMENTER_FILENAME

    if not _is_valid_model(hand_path):
        _download_from_candidates(HAND_LANDMARKER_URLS, hand_path)

    if not _is_valid_model(seg_path):
        _download_from_candidates(SELFIE_SEGMENTER_URLS, seg_path)

    return hand_path, seg_path


if __name__ == "__main__":
    hand, seg = ensure_models()
    print(f"Hand model: {hand} ({hand.stat().st_size:,} bytes)")
    print(f"Segmenter model: {seg} ({seg.stat().st_size:,} bytes)")
