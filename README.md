# MindSculpt - Real-time Emotional Sculpting Air Canvas

A live webcam drawing app where you sketch in the air with hand gestures while an emotional mesh updates beside the camera feed in real time.

## Overview

This project now behaves much closer to `janusdesigns/air-canvas`: it opens a continuous live view, tracks your hand, lets you draw with a pointed index finger, and shows an always-updating visual response instead of waiting for a fixed two-minute session to finish.

## Features

- Live air drawing with one-finger pointing
- Real-time gesture analysis with MediaPipe
- Real-time audio analysis with librosa and sounddevice
- Live emotional mesh preview rendered in the same window
- Graceful fallbacks when optional ML or API packages are missing
- Session snapshots and optional Claude reflection when you quit

## Requirements

- Python 3.9+
- Webcam
- Optional microphone

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python mindsculpt.py
```

Controls:

```text
Point with index finger  Draw
1-5                      Change color
C                        Clear all strokes
Q / Esc                  Quit and save session
```

Optional flags:

```bash
python mindsculpt.py --help

--no-camera     Disable camera input
--no-audio      Disable audio input
--headless      Run without the live window
--api-key KEY   Anthropic API key for Claude reflections
--duration SEC  Auto-stop after N seconds, or 0 to run until quit
```

## Architecture

```text
Webcam -> MediaPipe Hands -> gesture features + pointer state
Mic -> librosa/sounddevice -> audio features
                 |
                 v
        Emotion fusion model/fallback
                 |
                 v
   Live drawing overlay + emotional mesh panel
```

## Files

```text
mindsculpt.py         Main live application loop and UI
gesture_analyzer.py   Hand tracking and drawing gestures
audio_analyzer.py     Audio capture and feature extraction
emotion_fusion.py     ONNX/PyTorch wrapper with safe fallback logic
mesh_deformer.py      Emotional mesh deformation logic
session_manager.py    Session snapshots and saved summaries
claude_integration.py Optional Claude reflection support
```

## Troubleshooting

If the camera does not open, try:

```bash
python mindsculpt.py --no-camera
```

If the microphone is unavailable, try:

```bash
python mindsculpt.py --no-audio
```

If rendering feels heavy, reduce the mesh detail in [mindsculpt.py](/C:/Users/etien/claude/Claude-Builder-Hackathon/mindsculpt.py).

## License

MIT License
