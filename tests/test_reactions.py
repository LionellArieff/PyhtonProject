"""Unit tests for gesture geometry classifiers, visual effects, and main helpers."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

import effects
import gestures
import main


def _pt(x: float, y: float) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=0.0)


def _make_thumbs_up(cx: float) -> list[SimpleNamespace]:
    lm = [_pt(cx, 0.70)] * 21
    lm[0] = _pt(cx, 0.75)
    lm[1], lm[2], lm[3], lm[4] = _pt(cx - 0.03, 0.68), _pt(cx - 0.04, 0.60), _pt(cx - 0.04, 0.52), _pt(cx - 0.04, 0.43)
    lm[5], lm[6], lm[8] = _pt(cx + 0.02, 0.62), _pt(cx + 0.05, 0.64), _pt(cx + 0.01, 0.67)
    lm[9], lm[10], lm[12] = _pt(cx + 0.02, 0.66), _pt(cx + 0.05, 0.68), _pt(cx + 0.01, 0.71)
    lm[13], lm[14], lm[16] = _pt(cx + 0.02, 0.70), _pt(cx + 0.05, 0.72), _pt(cx + 0.01, 0.74)
    lm[17], lm[18], lm[20] = _pt(cx + 0.02, 0.74), _pt(cx + 0.05, 0.75), _pt(cx + 0.01, 0.76)
    return lm


def _make_thumbs_down(cx: float) -> list[SimpleNamespace]:
    lm = [_pt(cx, 0.50)] * 21
    lm[0] = _pt(cx, 0.45)
    lm[1], lm[2], lm[3], lm[4] = _pt(cx - 0.03, 0.52), _pt(cx - 0.04, 0.60), _pt(cx - 0.04, 0.68), _pt(cx - 0.04, 0.78)
    lm[5], lm[6], lm[8] = _pt(cx + 0.02, 0.56), _pt(cx + 0.05, 0.54), _pt(cx + 0.01, 0.50)
    lm[9], lm[10], lm[12] = _pt(cx + 0.02, 0.52), _pt(cx + 0.05, 0.50), _pt(cx + 0.01, 0.47)
    lm[13], lm[14], lm[16] = _pt(cx + 0.02, 0.48), _pt(cx + 0.05, 0.47), _pt(cx + 0.01, 0.45)
    lm[17], lm[18], lm[20] = _pt(cx + 0.02, 0.45), _pt(cx + 0.05, 0.44), _pt(cx + 0.01, 0.43)
    return lm


def _make_rock_on(cx: float) -> list[SimpleNamespace]:
    lm = [_pt(cx, 0.70)] * 21
    lm[0] = _pt(cx, 0.75)
    lm[5], lm[6], lm[8] = _pt(cx - 0.04, 0.62), _pt(cx - 0.04, 0.54), _pt(cx - 0.04, 0.44)
    lm[9], lm[10], lm[12] = _pt(cx - 0.01, 0.61), _pt(cx - 0.01, 0.62), _pt(cx - 0.01, 0.69)
    lm[13], lm[14], lm[16] = _pt(cx + 0.02, 0.62), _pt(cx + 0.02, 0.63), _pt(cx + 0.02, 0.70)
    lm[17], lm[18], lm[20] = _pt(cx + 0.05, 0.63), _pt(cx + 0.05, 0.55), _pt(cx + 0.05, 0.45)
    return lm


def _make_peace(cx: float) -> list[SimpleNamespace]:
    lm = [_pt(cx, 0.70)] * 21
    lm[0] = _pt(cx, 0.78)
    lm[5], lm[6], lm[8] = _pt(cx - 0.03, 0.62), _pt(cx - 0.04, 0.53), _pt(cx - 0.05, 0.42)
    lm[9], lm[10], lm[12] = _pt(cx + 0.01, 0.61), _pt(cx + 0.02, 0.52), _pt(cx + 0.03, 0.41)
    lm[13], lm[14], lm[16] = _pt(cx + 0.03, 0.63), _pt(cx + 0.03, 0.64), _pt(cx + 0.03, 0.71)
    lm[17], lm[18], lm[20] = _pt(cx + 0.05, 0.65), _pt(cx + 0.05, 0.66), _pt(cx + 0.05, 0.72)
    return lm


def _make_open_palm(cx: float) -> list[SimpleNamespace]:
    lm = [_pt(cx, 0.70)] * 21
    lm[0] = _pt(cx, 0.80)
    lm[4] = _pt(cx - 0.11, 0.62)
    lm[5], lm[6], lm[8] = _pt(cx - 0.04, 0.62), _pt(cx - 0.05, 0.53), _pt(cx - 0.06, 0.42)
    lm[9], lm[10], lm[12] = _pt(cx - 0.01, 0.61), _pt(cx - 0.01, 0.51), _pt(cx - 0.01, 0.40)
    lm[13], lm[14], lm[16] = _pt(cx + 0.02, 0.62), _pt(cx + 0.03, 0.52), _pt(cx + 0.04, 0.42)
    lm[17], lm[18], lm[20] = _pt(cx + 0.05, 0.64), _pt(cx + 0.06, 0.55), _pt(cx + 0.07, 0.46)
    return lm


def _make_ok_sign(cx: float) -> list[SimpleNamespace]:
    lm = [_pt(cx, 0.70)] * 21
    lm[0] = _pt(cx, 0.80)
    lm[4] = _pt(cx - 0.03, 0.58)
    lm[5], lm[6], lm[8] = _pt(cx - 0.03, 0.62), _pt(cx - 0.04, 0.58), _pt(cx - 0.03, 0.59)
    lm[9], lm[10], lm[12] = _pt(cx - 0.01, 0.61), _pt(cx - 0.01, 0.51), _pt(cx - 0.01, 0.40)
    lm[13], lm[14], lm[16] = _pt(cx + 0.02, 0.62), _pt(cx + 0.03, 0.52), _pt(cx + 0.04, 0.42)
    lm[17], lm[18], lm[20] = _pt(cx + 0.05, 0.64), _pt(cx + 0.06, 0.55), _pt(cx + 0.07, 0.46)
    return lm


def _make_pointing_up(cx: float) -> list[SimpleNamespace]:
    lm = [_pt(cx, 0.70)] * 21
    lm[0] = _pt(cx, 0.78)
    lm[4] = _pt(cx + 0.01, 0.66)
    lm[5], lm[6], lm[8] = _pt(cx - 0.02, 0.62), _pt(cx - 0.02, 0.52), _pt(cx - 0.02, 0.41)
    lm[9], lm[10], lm[12] = _pt(cx + 0.01, 0.62), _pt(cx + 0.01, 0.63), _pt(cx + 0.01, 0.70)
    lm[13], lm[14], lm[16] = _pt(cx + 0.03, 0.63), _pt(cx + 0.03, 0.64), _pt(cx + 0.03, 0.71)
    lm[17], lm[18], lm[20] = _pt(cx + 0.05, 0.65), _pt(cx + 0.05, 0.66), _pt(cx + 0.05, 0.72)
    return lm


def _make_heart_pair(cx: float, cy: float) -> tuple[list[SimpleNamespace], list[SimpleNamespace]]:
    h1 = [_pt(cx - 0.12, cy)] * 21
    h2 = [_pt(cx + 0.12, cy)] * 21
    h1[0], h2[0] = _pt(cx - 0.14, cy + 0.06), _pt(cx + 0.14, cy + 0.06)
    h1[9], h2[9] = _pt(cx - 0.08, cy - 0.05), _pt(cx + 0.08, cy - 0.05)
    h1[4], h2[4] = _pt(cx - 0.01, cy + 0.06), _pt(cx + 0.01, cy + 0.06)
    h1[8], h2[8] = _pt(cx - 0.01, cy - 0.08), _pt(cx + 0.01, cy - 0.08)
    h1[12], h2[12] = _pt(cx - 0.02, cy - 0.07), _pt(cx + 0.02, cy - 0.07)
    return h1, h2


class TestGestureGeometry(unittest.TestCase):
    def test_single_hand_classifiers_mutually_exclusive(self) -> None:
        samples = {
            "thumbs_up": _make_thumbs_up(0.4),
            "thumbs_down": _make_thumbs_down(0.4),
            "rock_on": _make_rock_on(0.4),
            "peace": _make_peace(0.4),
            "open_palm": _make_open_palm(0.4),
            "ok_sign": _make_ok_sign(0.4),
            "pointing_up": _make_pointing_up(0.4),
        }
        classifiers = {
            "thumbs_up": gestures._is_thumbs_up,
            "thumbs_down": gestures._is_thumbs_down,
            "rock_on": gestures._is_rock_on,
            "peace": gestures._is_peace_sign,
            "open_palm": gestures._is_open_palm,
            "ok_sign": gestures._is_ok_sign,
            "pointing_up": gestures._is_pointing_up,
        }
        for name, lm in samples.items():
            matched = [cname for cname, fn in classifiers.items() if fn(lm)]
            self.assertEqual(matched, [name], f"Expected {name}, got {matched}")

    def test_detect_heart_pairs_single_and_double(self) -> None:
        h1, h2 = _make_heart_pair(0.3, 0.5)
        centers1, used1 = gestures._detect_heart_pairs([h1, h2], 1280, 720)
        self.assertEqual(len(centers1), 1)
        self.assertEqual(used1, {0, 1})

        h3, h4 = _make_heart_pair(0.7, 0.5)
        centers2, used2 = gestures._detect_heart_pairs([h1, h2, h3, h4], 1280, 720)
        self.assertEqual(len(centers2), 2)
        self.assertEqual(used2, {0, 1, 2, 3})


class TestEffectsManager(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = effects.EffectsManager()
        self.frame = np.full((360, 640, 3), 110, dtype=np.uint8)
        self.mask = np.zeros((360, 640), dtype=np.float32)
        self.mask[100:360, 220:420] = 1.0

    def test_idle_fast_path_returns_unchanged_frame(self) -> None:
        self.assertEqual(self.fx.active_effect_names(), [])
        out = self.fx.render(self.frame, self.mask)
        self.assertIs(out, self.frame)

    def test_all_nine_effects_render_and_clear(self) -> None:
        all_names = (
            "rain",
            "hearts",
            "fireworks",
            "lasers",
            "balloons",
            "confetti",
            "snow",
            "sparkles",
            "matrix",
        )
        for name in all_names:
            self.fx.clear()
            self.fx.update(0.01, 640, 360)
            if name == "hearts":
                self.fx.trigger("hearts", [(320, 200)])
            else:
                self.fx.trigger(name)

            self.assertEqual(len(self.fx.active_effect_names()), 1)
            for _ in range(15):
                self.fx.update(0.05, 640, 360)
            out = self.fx.render(self.frame, self.mask)
            self.assertEqual(out.shape, self.frame.shape)
            self.assertEqual(out.dtype, np.uint8)
            diff = float(np.abs(out.astype(np.float32) - self.frame.astype(np.float32)).mean())
            self.assertGreater(diff, 0.5, f"Effect {name} rendered no visible change")

        self.fx.clear()
        self.assertEqual(self.fx.active_effect_names(), [])


class TestMainHelpers(unittest.TestCase):
    def test_prepare_inference_rgb_downscales_wide_frames(self) -> None:
        wide = np.zeros((720, 1280, 3), dtype=np.uint8)
        rgb = main._prepare_inference_rgb(wide)
        self.assertEqual(rgb.shape, (360, 640, 3))

    def test_warning_and_recording_badge_draw_cleanly(self) -> None:
        canvas = np.zeros((360, 640, 3), dtype=np.uint8)
        main.draw_black_frame_warning(canvas)
        main.draw_recording_badge(canvas, 12.0)
        self.assertGreater(int(canvas.max()), 100)


if __name__ == "__main__":
    unittest.main()
