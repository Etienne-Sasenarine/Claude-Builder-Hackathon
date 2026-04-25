"""
Derived gesture metrics for MindSculpt sessions.
"""

from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class SessionMetrics:
    totalStrokes: int = 0
    totalPoints: int = 0
    totalDistance: float = 0.0
    averageSpeed: float = 0.0
    maxSpeed: float = 0.0
    directionChanges: int = 0
    pauseCount: int = 0
    drawingDurationSeconds: float = 0.0
    activeDrawingTimeSeconds: float = 0.0
    openPalmEvents: int = 0
    fistEvents: int = 0
    boundingBoxSize: float = 0.0
    averageStrokeLength: float = 0.0
    movementEnergy: str = "low"
    smoothness: str = "smooth"
    density: str = "sparse"
    expansion: str = "contained"
    fragmentation: str = "minimal"
    pacePattern: str = "slow"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class GestureMetricsTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.start_time: Optional[float] = None
        self.last_timestamp: Optional[float] = None
        self.last_point: Optional[np.ndarray] = None
        self.last_vector: Optional[np.ndarray] = None
        self.total_points = 0
        self.total_strokes = 0
        self.total_distance = 0.0
        self.speed_sum = 0.0
        self.speed_count = 0
        self.max_speed = 0.0
        self.direction_changes = 0
        self.pause_count = 0
        self.active_time = 0.0
        self.open_palm_events = 0
        self.fist_events = 0
        self.stroke_length_acc = 0.0
        self.bbox_min = np.array([1.0, 1.0], dtype=np.float32)
        self.bbox_max = np.array([0.0, 0.0], dtype=np.float32)

    def start(self, timestamp: float):
        self.reset()
        self.start_time = timestamp
        self.last_timestamp = timestamp

    def mark_open_palm(self):
        self.open_palm_events += 1

    def mark_fist(self):
        self.fist_events += 1

    def add_stroke(self, stroke_length: float):
        self.total_strokes += 1
        self.stroke_length_acc += max(0.0, stroke_length)

    def pause(self):
        self.pause_count += 1

    def update_point(self, point: Tuple[float, float], timestamp: float):
        p = np.array(point, dtype=np.float32)
        self.total_points += 1
        self.bbox_min = np.minimum(self.bbox_min, p)
        self.bbox_max = np.maximum(self.bbox_max, p)

        if self.last_timestamp is not None:
            dt = max(1e-3, timestamp - self.last_timestamp)
            self.active_time += dt

        if self.last_point is not None:
            delta = p - self.last_point
            dist = float(np.linalg.norm(delta))
            self.total_distance += dist
            dt = max(1e-3, timestamp - (self.last_timestamp or timestamp))
            speed = dist / dt
            self.max_speed = max(self.max_speed, speed)
            self.speed_sum += speed
            self.speed_count += 1
            if dist > 1e-6:
                vec = delta / (dist + 1e-6)
                if self.last_vector is not None and float(np.dot(vec, self.last_vector)) < 0.62:
                    self.direction_changes += 1
                self.last_vector = vec

        self.last_point = p
        self.last_timestamp = timestamp

    def finalize(self, timestamp: float) -> SessionMetrics:
        duration = 0.0
        if self.start_time is not None:
            duration = max(0.0, timestamp - self.start_time)
        avg_speed = self.speed_sum / max(1, self.speed_count)
        area = float((self.bbox_max[0] - self.bbox_min[0]) * (self.bbox_max[1] - self.bbox_min[1]))
        avg_stroke_len = self.stroke_length_acc / max(1, self.total_strokes)
        density_v = self.total_points / max(0.1, self.active_time)
        frag_score = self.direction_changes / max(1, self.total_points)

        movement = "low" if avg_speed < 0.03 else "medium" if avg_speed < 0.08 else "high"
        smoothness = "smooth" if self.direction_changes < 18 else "mixed" if self.direction_changes < 46 else "jagged"
        density = "sparse" if density_v < 55 else "moderate" if density_v < 110 else "dense"
        expansion = "contained" if area < 0.08 else "balanced" if area < 0.22 else "expansive"
        fragmentation = "minimal" if frag_score < 0.05 else "moderate" if frag_score < 0.14 else "high"
        pace = "slow" if avg_speed < 0.03 else "varied" if avg_speed < 0.08 else "rapid"

        return SessionMetrics(
            totalStrokes=self.total_strokes,
            totalPoints=self.total_points,
            totalDistance=self.total_distance,
            averageSpeed=avg_speed,
            maxSpeed=self.max_speed,
            directionChanges=self.direction_changes,
            pauseCount=self.pause_count,
            drawingDurationSeconds=duration,
            activeDrawingTimeSeconds=self.active_time,
            openPalmEvents=self.open_palm_events,
            fistEvents=self.fist_events,
            boundingBoxSize=area,
            averageStrokeLength=avg_stroke_len,
            movementEnergy=movement,
            smoothness=smoothness,
            density=density,
            expansion=expansion,
            fragmentation=fragmentation,
            pacePattern=pace,
        )

