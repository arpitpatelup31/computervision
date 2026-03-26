# Virtual Mouse 🖱️

Control your computer's mouse cursor using hand gestures captured through your webcam.

## Features

- **Cursor Movement**: Move your index finger to control the mouse cursor
- **Left Click**: Raise only your middle finger
- **Right Click**: Raise only your index finger
- **Scroll**: Raise both index + middle fingers and move hand up/down

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the hand landmarker model

The model file (`hand_landmarker.task`) should already be included. If missing, download it:

```bash
wget -O hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

### 3. Run

```bash
python main.py
```

> **Note**: Use your conda Python if system Python doesn't have the packages:
> ```bash
> /home/arpit/anaconda3/bin/python3 main.py
> ```

## Gestures

| Gesture | Action |
|---|---|
| ☝️ Index finger only | Right click |
| 🖕 Middle finger only | Left click |
| ✌️ Index + Middle up | Scroll (move hand up/down) |
| 🖐️ Open hand / fist | Move cursor only |

## Controls

- Press **`q`** on the camera window to quit

## Requirements

- Python 3.10+
- Webcam
- Linux (tested on Ubuntu)
