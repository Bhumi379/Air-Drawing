# 🖐️✏️ Air Drawing System

Draw virtually in the air using your hand — no pen, no paper! The camera detects your finger movement and draws lines on screen following your finger's path.

## Features

- **Real-time hand tracking** using MediaPipe
- **Index finger drawing** — raise only your index finger to draw
- **Color palette** — Blue, Green, Red, Yellow, White + Eraser
- **Toolbar gestures** — raise two fingers (index + middle) to select colors/tools
- **Pause drawing** — make a fist or lower all fingers
- **Save drawings** — press `S` or use the Save button to export as PNG
- **Adjustable brush size** — press `+` / `-` keys

## Gestures

| Gesture | Action |
|---|---|
| ☝️ Index finger only | Draw on canvas |
| ✌️ Two fingers (index + middle) | Select toolbar buttons (hover over color/tool) |
| ✊ Fist / all fingers down | Pause drawing (lift pen) |

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `ESC` | Exit |
| `S` | Save drawing to `saved_drawings/` |
| `C` | Clear canvas |
| `+` / `-` | Increase / decrease brush size |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # macOS/Linux

pip install opencv-python mediapipe numpy
```

## Run

```bash
python air_draw.py
```

## Saved Drawings

Drawings are saved as PNG files in the `saved_drawings/` folder, ready for future ML-based recognition (e.g., classifying shapes like "sun", "car", "tree").

## Requirements

- Python 3.8+
- Webcam
- opencv-python
- mediapipe
- numpy
