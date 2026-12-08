# FaceTime-Style Gesture Reactions (Python + OpenCV + MediaPipe)

Real-time webcam reaction effects inspired by iPhone/macOS FaceTime hand gestures. Uses MediaPipe `HandLandmarker` (up to 4 hands / multi-person) and `ImageSegmenter` (`selfie_segmenter_landscape`) so background effects like fireworks, lasers, Matrix rain, rain, and snow layer naturally behind and around people.

## Gestures & Effects

| Gesture | Effect | Hotkey | Layering |
| --- | --- | --- | --- |
| **2 Thumbs Down** | Rain & Storm (with lightning) | `1` | Background + Foreground |
| **Heart Hands** (2 hands forming a heart) | Floating 3D Glossy Red Hearts | `2` | Foreground (spawns from hands) |
| **2 Thumbs Up** | Fireworks | `3` | Behind segmented person(s) |
| **2 Rock-On / Metal Horns** | Neon Laser Light Show | `4` | Behind segmented person(s) |
| **1 Peace Sign** | Floating 3D Party Balloons | `5` | Foreground |
| **2 Peace Signs** | Tumbling Party Confetti | `6` | Foreground |
| **2 Open Palms** | Winter Snowfall | `7` | Background + Foreground |
| **1 OK Sign** | Twinkling Golden Sparkles | `8` | Foreground |
| **2 Pointing Up** | Cyberpunk Matrix Digital Rain | `9` | Behind segmented person(s) |

## Installation

```powershell
pip install -r requirements.txt
```

MediaPipe model bundles (`hand_landmarker.task` and `selfie_segmenter_landscape.tflite`) are downloaded automatically into `models/` on first run by `models_loader.py`.

## Usage

Run with your default webcam:

```powershell
python main.py
```

Optional CLI arguments:

```powershell
python main.py --camera 0 --width 1280 --height 720 --backend auto
python main.py --video path\to\video.mp4
```

### Keyboard Controls

- `1`–`9`: Manually trigger Rain / Hearts / Fireworks / Lasers / Balloons / Confetti / Snow / Sparkles / Matrix
- `S`: Save a PNG screenshot to `captures/`
- `R`: Start / stop recording an MP4 video to `captures/`
- `C`: Clear all active effects
- `H`: Toggle hand landmark skeleton overlay
- `M`: Toggle bottom-right PiP segmentation mask preview
- `Q` / `ESC`: Quit

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

## Windows Webcam Troubleshooting

If the camera opens with a black screen on Windows laptops (e.g. Lenovo):

1. Check the physical camera privacy shutter on the top bezel of the screen.
2. Check the keyboard privacy toggle (`Fn + F8`) or **Lenovo Vantage → Camera Privacy**.
3. Enable camera access for desktop apps under **Windows Settings → Privacy & security → Camera**.
4. Try forcing a specific backend or resolution:
   ```powershell
   python main.py --backend dshow --width 640 --height 480
   ```
