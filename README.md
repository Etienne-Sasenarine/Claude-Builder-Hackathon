# MindSculpt - Gesture-Based Creative Reflection

A live webcam drawing app where you shape expressive 3D sculpture from hand movement, then receive a gentle reflection based on movement and visual patterns.

## Overview

Core tagline: **Movement goes in -> 3D expression comes out -> insight comes back.**

MindSculpt is a reflective creative tool. It does not diagnose, treat, or replace professional care.

## Features

- MindSculpt-branded control overlay
- Expression Mode selection (`calm`, `overwhelmed`, `anger`, `scattered`, `hopeful`, `numb`, `custom`)
- Stroke Style selection (`balloon`, `ribbon`, `glass`, `spark`, plus optional styles)
- Gesture-first 3D drawing with dynamic style changes from movement speed/sharpness
- Session summary and safety-focused reflection panel after finishing
- Privacy-safe storage: no raw camera video is persisted or transmitted

## Requirements

- Python 3.9+
- Webcam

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
E                         Edit optional written context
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
--headless      Run without the live window
--duration SEC  Auto-stop after N seconds, or 0 to run until quit
```

## Architecture

```text
Webcam -> MediaPipe Hands -> gesture features + pointer state
                 |
                 v
Session metrics + style dynamics -> Live expressive 3D sculpture
                 |
                 v
Finish Reflection -> Summary panel + gentle reflection prompts
```

## Files

```text
mindsculpt.py         Main live application loop and UI
gesture_analyzer.py   Hand tracking and drawing gestures
expression_modes.py   Expression mode and style configuration
session_metrics.py    Derived gesture/session metrics
reflection_engine.py  Safe non-clinical reflection generation
```

## Troubleshooting

If the camera does not open, try:

```bash
python mindsculpt.py --no-camera
```

If rendering feels heavy, reduce the mesh detail in [mindsculpt.py](/C:/Users/etien/claude/Claude-Builder-Hackathon/mindsculpt.py).

## License

MIT License
