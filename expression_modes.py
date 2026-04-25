"""
MindSculpt expression mode and stroke style configuration.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple


Color = Tuple[int, int, int]  # BGR for OpenCV


@dataclass(frozen=True)
class ModeConfig:
    name: str
    palette: List[Color]
    jitter: float
    glow: float
    thickness: float
    fragmentation: float
    drift_y: float
    opacity: float


EXPRESSION_MODES: Dict[str, ModeConfig] = {
    "calm": ModeConfig(
        name="calm",
        palette=[(230, 190, 170), (240, 205, 180), (248, 220, 195)],
        jitter=0.0008,
        glow=0.65,
        thickness=0.95,
        fragmentation=0.05,
        drift_y=-0.0012,
        opacity=0.8,
    ),
    "overwhelmed": ModeConfig(
        name="overwhelmed",
        palette=[(90, 70, 235), (80, 120, 250), (120, 170, 255)],
        jitter=0.005,
        glow=1.25,
        thickness=1.25,
        fragmentation=0.35,
        drift_y=0.0,
        opacity=0.95,
    ),
    "anger": ModeConfig(
        name="anger",
        palette=[(40, 100, 255), (30, 140, 255), (60, 180, 255)],
        jitter=0.007,
        glow=1.4,
        thickness=1.35,
        fragmentation=0.45,
        drift_y=0.0,
        opacity=1.0,
    ),
    "scattered": ModeConfig(
        name="scattered",
        palette=[(220, 130, 255), (150, 210, 255), (255, 210, 150)],
        jitter=0.0095,
        glow=1.0,
        thickness=1.05,
        fragmentation=0.65,
        drift_y=0.0,
        opacity=0.9,
    ),
    "hopeful": ModeConfig(
        name="hopeful",
        palette=[(225, 200, 255), (220, 220, 255), (245, 240, 255)],
        jitter=0.0016,
        glow=1.0,
        thickness=1.0,
        fragmentation=0.08,
        drift_y=-0.0024,
        opacity=0.9,
    ),
    "numb": ModeConfig(
        name="numb",
        palette=[(122, 122, 138), (132, 132, 148), (108, 108, 124)],
        jitter=0.0012,
        glow=0.4,
        thickness=0.88,
        fragmentation=0.15,
        drift_y=0.0,
        opacity=0.52,
    ),
    "custom": ModeConfig(
        name="custom",
        palette=[],
        jitter=0.0,
        glow=1.0,
        thickness=1.0,
        fragmentation=0.0,
        drift_y=0.0,
        opacity=1.0,
    ),
}


STROKE_STYLES: List[str] = [
    "balloon",
    "ribbon",
    "glass",
    "spark",
    "smoke",
    "crystal",
    "thread",
    "ink",
]


def mode_names() -> List[str]:
    return list(EXPRESSION_MODES.keys())

