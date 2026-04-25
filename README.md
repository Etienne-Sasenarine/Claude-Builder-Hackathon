# MindSculpt - Gesture-Based Creative Reflection

A live webcam drawing app where you shape expressive 3D sculpture from hand movement, then receive a gentle reflection based on movement and visual patterns.

## Overview

Core tagline: **Movement goes in -> 3D expression comes out -> insight comes back.**

MindSculpt is a reflective creative tool. It does not diagnose, treat, or replace professional care.

## Features

- MindSculpt-branded control overlay and landing experience
- Expression Mode selection (Calm, Overwhelmed, Anger, Scattered, Hopeful, Numb, Custom)
- Stroke Style selection (Balloon, Ribbon, Glass, Smoke, Crystal, Spark, Thread, Ink)
- Gesture-first 3D drawing with dynamic style changes from movement speed/sharpness
- Session summary and safety-focused reflection panel after finishing
- Privacy-safe storage: no raw camera video is persisted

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
S                         Start Reflection
F                         Finish Reflection and open reflection panel
[ / ]                     Previous/next Expression Mode
; / '                     Previous/next Stroke Style
Point/Pinch               Draw expressive strokes
Open palm (3s)            Build first 3D object or add another 3D layer
Thumbs up (hold)          Cycle brush color in Custom mode
Q / Esc                   Quit
```

Safety note:

MindSculpt is a reflective creative tool. It does not diagnose, treat, or replace professional care.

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
