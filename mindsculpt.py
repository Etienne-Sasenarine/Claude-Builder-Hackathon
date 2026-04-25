"""
MindSculpt - Live air canvas with snap-to-3D conversion.
"""

import argparse
import json
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from bootstrap import ensure_user_site_on_path

ensure_user_site_on_path()

import cv2
import numpy as np

from expression_modes import EXPRESSION_MODES, STROKE_STYLES, mode_names
from reflection_engine import build_reflection, dominant_visual_description
from gesture_analyzer import GestureAnalyzer
from session_metrics import GestureMetricsTracker
from prompt_system import get_session_prompts, get_prompt_reflection, get_session_summary


class MindSculptApp:
    """Live camera drawing app with a split-screen object workspace."""

    SESSION_DURATION = 0
    WINDOW_NAME = "MindSculpt Air Canvas"
    TARGET_FRAME_INTERVAL = 1.0 / 60.0
    CAMERA_WIDTH = 960
    WORKSPACE_WIDTH = 960
    PANEL_HEIGHT = 540
    DRAW_COLORS = [
        (255, 160, 122),
        (135, 206, 250),
        (152, 251, 152),
        (255, 228, 181),
        (221, 160, 221),
        (108, 223, 255),
        (255, 214, 120),
        (255, 129, 174),
        (182, 150, 255),
        (180, 255, 212),
    ]
    UI_BG = (18, 20, 24)
    UI_BORDER = (112, 118, 128)
    UI_TEXT = (212, 216, 224)
    UI_ACCENT = (255, 178, 92)
    ROTATE_GAIN = 0.42
    PAN_GAIN = 0.2
    ZOOM_GAIN = 0.055

    def __init__(
        self,
        use_camera: bool = True,
        api_key: str = None,
        headless: bool = False,
    ):
        self.use_camera = use_camera
        self.headless = headless

        self.gesture_analyzer = GestureAnalyzer() if use_camera else None
        self.metrics_tracker = GestureMetricsTracker()

        self.cap = None
        if use_camera:
            self.cap = cv2.VideoCapture(0)
            if self.cap is not None:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.CAMERA_WIDTH)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.PANEL_HEIGHT)
            if not self.cap or not self.cap.isOpened():
                print("Warning: Could not open camera")
                self.cap = None

        self.running = False
        self.session_start_time = None
        self.runtime_start_time = None
        self.current_emotional_state = {"agitation": 0.0, "openness": 0.0, "chaos": 0.0, "withdrawal": 0.0}
        self.current_stroke: List[Tuple[float, float]] = []
        self.completed_strokes: List[Dict[str, object]] = []
        self.color_index = 0
        self.last_pointer = None
        self.last_frame_time = time.time()
        self.last_camera_frame = None
        self.last_stats_time = 0.0

        self.object_mode = False
        self.object_data: Optional[Dict[str, object]] = None
        self.object_layers: List[Dict[str, object]] = []
        self.object_rotation = np.array([0.45, -0.2, 0.0], dtype=np.float32)
        self.object_pan = np.array([0.0, 0.0], dtype=np.float32)
        self.object_zoom = 1.0
        self.object_control_mode = "rotate"
        self.object_rotation_velocity = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.object_pan_velocity = np.array([0.0, 0.0], dtype=np.float32)
        self.object_zoom_velocity = 0.0
        self.snap_flash_until = 0.0
        self.last_snap_label = "Open palm to freeze"
        self.open_palm_start_time = None
        self.last_open_palm_freeze = 0.0
        self.open_palm_navigation_start = None
        self.last_open_palm_navigation = 0.0
        self.last_pinch_pos = None
        self.fist_start_time = None
        self.last_fist_clear_time = 0.0
        self.sketch_dirty = False
        self.thumbs_up_start_time = None
        self.last_new_gesture_time = 0.0
        self.gallery_mode = False
        self.saved_designs: List[Dict[str, str]] = []
        self.export_dir = Path(__file__).resolve().parent / "saved_designs"
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.last_gesture_command_time = 0.0
        self.gesture_command_cooldown = 1.0
        self.layer_capture_mode = False
        self.pinch_history = deque(maxlen=6)
        self.mode_switch_hold_start = None
        self.color_cycle_hold_start = None
        self.app_state = "reflecting"  # reflecting | summary
        self.expression_mode = "calm"
        self.stroke_style = "balloon"
        self.pending_action: Optional[str] = None
        self.reflection_text = ""
        self.reflection_questions: List[str] = []
        self.session_summary_data: Dict[str, object] = {}
        self.user_context_text = ""
        self.editing_context = False
        self._setup_metric_state()
        self.ui_buttons = self._build_ui_buttons()

        # Prompt system state
        self.prompts_queue: List[Dict] = []
        self.current_prompt: Optional[Dict] = None
        self.completed_prompts: List[Dict] = []
        self.prompt_number: int = 0
        self.session_summary_title: str = ""
        self.session_summary_text: str = ""

        # Live drawing color state (updated per frame while drawing)
        self.live_speed_ema: float = 0.0
        self.live_sharp_flash_until: float = 0.0
        self.live_draw_density: float = 0.0
        self.live_is_paused: bool = False
        self.live_pause_start: float = 0.0

    def start(self):
        print("=" * 56)
        print("MindSculpt Air Canvas")
        print("=" * 56)
        print("Left: camera drawing. Right: sketch/object workspace. Pinch/point draws, open palm 3s builds 3D.")

        self._start_reflection()
        self.runtime_start_time = time.time()
        self.running = True

        if not self.headless:
            cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)

        self._main_loop()

    def _main_loop(self):
        while self.running:
            loop_start = time.time()
            runtime_elapsed = loop_start - self.runtime_start_time if self.runtime_start_time is not None else 0.0
            elapsed = loop_start - self.session_start_time
            delta_time = max(1e-3, loop_start - self.last_frame_time)
            self.last_frame_time = loop_start

            if self.SESSION_DURATION and elapsed >= self.SESSION_DURATION:
                print("\nConfigured session duration reached.")
                break

            frame = self._read_frame()
            gesture_features = None
            if frame is not None and self.gesture_analyzer:
                # MediaPipe video-mode timestamps must be strictly monotonic across the whole app run.
                gesture_features = self.gesture_analyzer.process_frame(frame, runtime_elapsed)

            if gesture_features:
                self._update_gesture_navigation(gesture_features, elapsed)
            if self.app_state == "reflecting" and gesture_features:
                self._update_drawing(gesture_features, elapsed)
                self._update_object_interaction(gesture_features, elapsed)
            self._apply_object_dynamics()

            if self.pending_action:
                self._handle_pending_action()

            if not self.headless:
                ui_frame = self._compose_ui(frame, elapsed, gesture_features, None)
                cv2.imshow(self.WINDOW_NAME, ui_frame)
                if cv2.getWindowProperty(self.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    self.running = False
                    break
                if not self._handle_keyboard():
                    break

            if elapsed - self.last_stats_time >= 1.0:
                mode = "object" if self.object_mode else "drawing"
                print(
                    f"Live state | mode={mode} | expression={self.expression_mode} | "
                    f"style={self.stroke_style} | strokes={len(self.completed_strokes)} | t={elapsed:.0f}s"
                )
                self.last_stats_time = elapsed

            remaining = self.TARGET_FRAME_INTERVAL - (time.time() - loop_start)
            if remaining > 0:
                time.sleep(remaining)

        self._end_session()

    def _read_frame(self) -> Optional[np.ndarray]:
        if self.cap is None:
            return self.last_camera_frame.copy() if self.last_camera_frame is not None else None

        ret, frame = self.cap.read()
        if not ret:
            return self.last_camera_frame.copy() if self.last_camera_frame is not None else None

        frame = cv2.flip(frame, 1)
        self.last_camera_frame = frame.copy()
        return frame

    def _update_drawing(self, gesture_features: Dict[str, object], elapsed: float):
        if self.object_mode:
            if self.current_stroke:
                self.current_stroke.clear()
            self.last_pointer = None
            return

        pointer_norm = gesture_features.get("pointer_norm")
        is_drawing = bool(gesture_features.get("is_drawing")) and pointer_norm is not None

        if is_drawing:
            # Update live color state
            velocity = float(gesture_features.get("velocity", 0.0))
            self.live_speed_ema = 0.8 * self.live_speed_ema + 0.2 * velocity
            self.live_draw_density = min(1.0, self.live_draw_density + 0.025)
            self.live_is_paused = False

            point = self._stylize_point((float(pointer_norm[0]), float(pointer_norm[1])), gesture_features)
            self._update_metrics_from_point(point, elapsed)
            if not self.current_stroke:
                self.current_stroke.append(point)
                self.current_stroke_speeds.append(0.0)
            else:
                last_point = self.current_stroke[-1]
                distance = np.hypot(point[0] - last_point[0], point[1] - last_point[1])
                if distance >= 0.005:
                    self.current_stroke.append(
                        (
                            float(last_point[0] * 0.35 + point[0] * 0.65),
                            float(last_point[1] * 0.35 + point[1] * 0.65),
                        )
                    )
                    self.current_stroke_speeds.append(float(gesture_features.get("velocity", 0.0)))
            self.sketch_dirty = True
            self.last_pointer = point
            self.metric_state["active_draw_time"] += max(0.0, elapsed - self.metric_state["last_metric_ts"])
            self.metric_state["last_metric_ts"] = elapsed
            return

        # Decay live state when not drawing
        self.live_draw_density = max(0.0, self.live_draw_density - 0.018)
        self.live_speed_ema = max(0.0, self.live_speed_ema * 0.92)
        if not self.live_is_paused and not is_drawing:
            self.live_is_paused = True
            self.live_pause_start = elapsed

        if len(self.current_stroke) > 2:
            stroke_len = 0.0
            for i in range(1, len(self.current_stroke)):
                p0 = self.current_stroke[i - 1]
                p1 = self.current_stroke[i]
                stroke_len += float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            self.completed_strokes.append(
                {
                    "points": self.current_stroke.copy(),
                    "color": self._active_color(),
                    "style": self.stroke_style,
                    "mode": self.expression_mode,
                    "energy": float(np.mean(self.current_stroke_speeds)) if self.current_stroke_speeds else 0.0,
                }
            )
            self.sketch_dirty = True
            self.metric_state["total_strokes"] += 1
            self.metrics_tracker.add_stroke(stroke_len)
        if elapsed - self.metric_state["last_draw_elapsed"] > 0.8:
            self.metric_state["pause_count"] += 1
            self.metrics_tracker.pause()
        self.current_stroke.clear()
        self.current_stroke_speeds.clear()
        self.last_pointer = None

    def _update_object_interaction(self, gesture_features: Dict[str, object], elapsed: float):
        is_open_palm = bool(gesture_features.get("is_open_palm"))
        is_pinching = bool(gesture_features.get("is_pinching"))
        is_fist = bool(gesture_features.get("is_fist"))
        is_thumbs_up = bool(gesture_features.get("is_thumbs_up"))
        hand_count = int(gesture_features.get("hand_count", 1))
        pinch_norm = gesture_features.get("pinch_norm")

        if is_thumbs_up:
            if self.object_mode:
                if self.mode_switch_hold_start is None:
                    self.mode_switch_hold_start = elapsed
                elif elapsed - self.mode_switch_hold_start >= 0.85 and elapsed - self.last_gesture_command_time >= self.gesture_command_cooldown:
                    direction = -1 if hand_count >= 2 else 1
                    self._cycle_object_control_mode(direction=direction)
                    self.last_gesture_command_time = elapsed
                    self.mode_switch_hold_start = None
            else:
                if self.color_cycle_hold_start is None:
                    self.color_cycle_hold_start = elapsed
                elif elapsed - self.color_cycle_hold_start >= 0.45 and elapsed - self.last_gesture_command_time >= self.gesture_command_cooldown:
                    self._cycle_brush_color()
                    self.last_gesture_command_time = elapsed
                    self.color_cycle_hold_start = None
            return
        else:
            self.mode_switch_hold_start = None
            self.color_cycle_hold_start = None

        if is_fist:
            self.metrics_tracker.mark_fist()
            if self.fist_start_time is None:
                self.fist_start_time = elapsed
            elif (
                self._has_prompt_ready_object()
                and elapsed - self.fist_start_time >= 1.25
                and elapsed - self.last_fist_clear_time >= 1.5
            ):
                self._finish_prompt_from_gesture()
                self.last_fist_clear_time = elapsed
                self.fist_start_time = None
            return
        else:
            self.fist_start_time = None

        if is_open_palm:
            self.metrics_tracker.mark_open_palm()
            if self.open_palm_start_time is None:
                self.open_palm_start_time = elapsed
            elif elapsed - self.open_palm_start_time >= 1.9 and elapsed - self.last_open_palm_freeze >= 1.5:
                if self.object_mode:
                    self.object_mode = False
                    self.layer_capture_mode = True
                    self.completed_strokes.clear()
                    self.current_stroke.clear()
                    self.sketch_dirty = False
                    self.last_pointer = None
                    self.last_snap_label = "Layer sketch mode (draw, then hold open palm 3s)"
                    self.last_open_palm_freeze = elapsed
                elif self.sketch_dirty:
                    if self._build_object_from_strokes():
                        self.snap_flash_until = time.time() + 0.35
                        if len(self.object_layers) > 1:
                            self.last_snap_label = f"Layer {len(self.object_layers)} added"
                        else:
                            self.last_snap_label = "Open palm built 3D object. Make a fist to finish this prompt."
                        self.last_open_palm_freeze = elapsed
                        print("Open palm held. Converted sketch to 3D object.")
                        self.completed_strokes.clear()
                        self.current_stroke.clear()
                        self.last_pointer = None
                        self.sketch_dirty = False
                        self.layer_capture_mode = False
                    else:
                        self.last_snap_label = "Draw more before freezing"
                        self.last_open_palm_freeze = elapsed
                else:
                    self.last_snap_label = "Draw a layer first, then hold open palm to build 3D"
                    self.last_open_palm_freeze = elapsed
                self.open_palm_start_time = None
        else:
            self.open_palm_start_time = None

        if self.object_mode and is_pinching and pinch_norm is not None:
            current = np.array(pinch_norm, dtype=np.float32)
            self.pinch_history.append(current)
            filtered = np.mean(np.array(self.pinch_history, dtype=np.float32), axis=0)
            if self.last_pinch_pos is not None:
                delta = filtered - self.last_pinch_pos
                if float(np.linalg.norm(delta)) < 0.0018:
                    delta = np.zeros_like(delta)
                if self.object_control_mode == "rotate":
                    self.object_rotation_velocity[1] += float(delta[0]) * self.ROTATE_GAIN
                    self.object_rotation_velocity[0] += float(delta[1]) * self.ROTATE_GAIN
                    self.object_rotation_velocity = np.clip(self.object_rotation_velocity, -0.34, 0.34)
                    self.last_snap_label = "Control: rotate"
                elif self.object_control_mode == "pan":
                    self.object_pan_velocity[0] += float(delta[0]) * self.PAN_GAIN
                    self.object_pan_velocity[1] += float(delta[1]) * self.PAN_GAIN
                    self.object_pan_velocity = np.clip(self.object_pan_velocity, -0.12, 0.12)
                    self.last_snap_label = "Control: pan"
                else:
                    self.object_zoom_velocity += float(-delta[1]) * self.ZOOM_GAIN
                    self.object_zoom_velocity = float(np.clip(self.object_zoom_velocity, -0.055, 0.055))
                    self.last_snap_label = "Control: zoom"
            self.last_pinch_pos = filtered
        else:
            self.last_pinch_pos = None
            self.pinch_history.clear()

    def _apply_object_dynamics(self):
        if not self.object_mode:
            self.object_rotation_velocity *= 0.0
            self.object_pan_velocity *= 0.0
            self.object_zoom_velocity = 0.0
            return

        self.object_rotation = self.object_rotation * 0.3 + (self.object_rotation + self.object_rotation_velocity) * 0.7
        self.object_pan = self.object_pan * 0.35 + (self.object_pan + self.object_pan_velocity) * 0.65
        self.object_zoom = float(np.clip(self.object_zoom + self.object_zoom_velocity, 0.55, 2.8))

        self.object_pan[0] = float(np.clip(self.object_pan[0], -1.35, 1.35))
        self.object_pan[1] = float(np.clip(self.object_pan[1], -1.0, 1.0))

        self.object_rotation_velocity *= 0.87
        self.object_pan_velocity *= 0.83
        self.object_zoom_velocity *= 0.8

    def _setup_metric_state(self):
        self.metric_state = {
            "total_points": 0,
            "total_strokes": 0,
            "total_distance": 0.0,
            "avg_speed_sum": 0.0,
            "avg_speed_count": 0,
            "max_speed": 0.0,
            "direction_changes": 0,
            "pause_count": 0,
            "active_draw_time": 0.0,
            "last_point": None,
            "last_vector": None,
            "last_draw_elapsed": 0.0,
            "last_metric_ts": 0.0,
            "bbox_min": np.array([1.0, 1.0], dtype=np.float32),
            "bbox_max": np.array([0.0, 0.0], dtype=np.float32),
        }
        self.current_stroke_speeds: List[float] = []

    def _build_ui_buttons(self) -> Dict[str, Tuple[int, int, int, int]]:
        return {
            "start": (26, 45, 190, 36),
            "finish": (228, 45, 190, 36),
            "reset": (430, 45, 190, 36),
            "mode_prev": (632, 45, 34, 36),
            "mode_next": (914, 45, 34, 36),
            "style_prev": (632, 88, 34, 36),
            "style_next": (914, 88, 34, 36),
        }

    def _on_mouse(self, event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for action, rect in self.ui_buttons.items():
            rx, ry, rw, rh = rect
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                self.pending_action = action
                break

    def _handle_pending_action(self):
        action = self.pending_action
        self.pending_action = None
        if action == "start":
            self._start_reflection()
        elif action == "finish":
            self._finish_reflection()
        elif action == "reset":
            self._clear_canvas("Sculpture reset", advance_prompt=True)
            self.object_layers.clear()
            self.object_data = None
            self.app_state = "reflecting"
            self.reflection_text = ""
            self.reflection_questions = []
            self.session_summary_data = {}
        elif action == "mode_prev":
            self._cycle_expression_mode(-1)
        elif action == "mode_next":
            self._cycle_expression_mode(1)
        elif action == "style_prev":
            self._cycle_stroke_style(-1)
        elif action == "style_next":
            self._cycle_stroke_style(1)

    def _start_reflection(self):
        # Initialise or advance the prompt queue
        if not self.prompts_queue or self.prompt_number >= len(self.prompts_queue):
            self.prompts_queue = get_session_prompts()
            self.completed_prompts = []
            self.prompt_number = 0
            self.session_summary_title = ""
            self.session_summary_text = ""

        self.current_prompt = self.prompts_queue[self.prompt_number]
        self.prompt_number += 1

        # Auto-select expression mode that matches the prompt feeling
        base_mode = self.current_prompt.get("base_mode", "calm")
        if base_mode in EXPRESSION_MODES:
            self.expression_mode = base_mode

        # Reset per-prompt state
        self.app_state = "reflecting"
        self.reflection_text = ""
        self.reflection_questions = []
        self.session_summary_data = {}
        self._setup_metric_state()
        self.metrics_tracker.start(0.0)
        self.session_start_time = time.time()
        self.completed_strokes.clear()
        self.current_stroke.clear()
        self.current_stroke_speeds.clear()
        self.object_mode = False
        self.object_data = None
        self.object_layers.clear()
        self.layer_capture_mode = False
        self.sketch_dirty = False
        self.last_pointer = None

        # Reset live color state
        self.live_speed_ema = 0.0
        self.live_sharp_flash_until = 0.0
        self.live_draw_density = 0.0
        self.live_is_paused = False
        self.live_pause_start = 0.0
        self.open_palm_navigation_start = None
        self.open_palm_start_time = None
        self.fist_start_time = None

        prompt_display = self.current_prompt["text"]
        n_total = len(self.prompts_queue)
        self.last_snap_label = f"Prompt {self.prompt_number}/{n_total}: {prompt_display}"

    def _finish_reflection(self):
        if self.app_state != "reflecting":
            return

        elapsed = max(0.0, time.time() - self.session_start_time) if self.session_start_time else 0.0
        metrics = self.metrics_tracker.finalize(elapsed).to_dict()
        metrics["expressionMode"] = self.expression_mode
        metrics["strokeStyle"] = self.stroke_style
        metrics["dominantVisualDescription"] = dominant_visual_description(metrics)
        self.session_summary_data = metrics

        if self.current_prompt:
            title, reflection, questions = get_prompt_reflection(self.current_prompt, metrics)
            self.completed_prompts.append({
                "prompt": self.current_prompt,
                "metrics": metrics,
                "reflection": reflection,
            })
        else:
            title, reflection, questions = build_reflection(metrics, self.user_context_text)

        self.reflection_text = f"{title}: {reflection}"
        self.reflection_questions = questions
        self.object_mode = False

        prompts_done = len(self.completed_prompts)
        remaining = len(self.prompts_queue) - prompts_done
        if remaining > 0:
            self.app_state = "summary"
            self.last_snap_label = (
                f"Prompt {prompts_done}/{len(self.prompts_queue)} done. "
                f"{remaining} remaining. Open palm for next prompt."
            )
        else:
            # All prompts complete — generate overall session summary
            sum_title, sum_text = get_session_summary(self.completed_prompts)
            self.session_summary_title = sum_title
            self.session_summary_text = sum_text
            self.app_state = "session_summary"
            self.last_snap_label = "Session complete. Open palm to start a new session."

    def _cycle_expression_mode(self, direction: int):
        keys = mode_names()
        idx = keys.index(self.expression_mode)
        self.expression_mode = keys[(idx + direction) % len(keys)]
        self.last_snap_label = f"Expression Mode: {self.expression_mode}"

    def _cycle_stroke_style(self, direction: int):
        idx = STROKE_STYLES.index(self.stroke_style)
        self.stroke_style = STROKE_STYLES[(idx + direction) % len(STROKE_STYLES)]
        self.last_snap_label = f"Stroke Style: {self.stroke_style}"

    def _active_color(self) -> Tuple[int, int, int]:
        # Prompt palette takes precedence; fall back to expression mode or custom
        if self.current_prompt and self.current_prompt.get("palette"):
            palette = self.current_prompt["palette"]
        else:
            cfg = EXPRESSION_MODES.get(self.expression_mode, EXPRESSION_MODES["custom"])
            palette = cfg.palette
            if not palette:
                return self.DRAW_COLORS[self.color_index]

        total = len(self.completed_strokes)
        base_b, base_g, base_r = palette[total % len(palette)]

        # --- Live movement modifiers ---
        # Speed: faster → brighter / more saturated (0.55–1.45)
        speed_norm = min(1.0, self.live_speed_ema * 10.0)
        brightness = 0.55 + 0.9 * speed_norm

        # Dense repeated drawing → darker, heavier
        darkness = 1.0 - 0.35 * min(1.0, self.live_draw_density)

        # Pausing → dims and desaturates
        pause_dim = 1.0
        if self.live_is_paused and self.live_pause_start > 0.0:
            pause_sec = time.time() - self.live_pause_start
            pause_dim = max(0.55, 1.0 - 0.3 * min(1.0, pause_sec / 1.5))

        b = float(base_b) * brightness * darkness * pause_dim
        g = float(base_g) * brightness * darkness * pause_dim
        r = float(base_r) * brightness * darkness * pause_dim

        # Sharp-turn flash: warm accent burst (yellow-orange tint)
        now = time.time()
        if now < self.live_sharp_flash_until:
            frac = (self.live_sharp_flash_until - now) / 0.15
            b = b * (1.0 - 0.5 * frac)
            g = min(255.0, g + 55.0 * frac)
            r = min(255.0, r + 80.0 * frac)

        return (
            int(np.clip(b, 0, 255)),
            int(np.clip(g, 0, 255)),
            int(np.clip(r, 0, 255)),
        )

    def _stylize_point(self, point: Tuple[float, float], gesture_features: Dict[str, object]) -> Tuple[float, float]:
        cfg = EXPRESSION_MODES.get(self.expression_mode, EXPRESSION_MODES["custom"])
        jitter = float(cfg.jitter)
        if jitter <= 1e-6:
            return point
        velocity = float(gesture_features.get("velocity", 0.0))
        scale = 0.45 + min(1.2, velocity * 1.2)
        jitter_vec = np.random.normal(0.0, jitter * scale, 2)
        p = np.clip(np.array(point, dtype=np.float32) + jitter_vec, 0.0, 1.0)
        return (float(p[0]), float(p[1]))

    def _update_metrics_from_point(self, point: Tuple[float, float], elapsed: float):
        m = self.metric_state
        m["total_points"] += 1
        p = np.array(point, dtype=np.float32)
        m["bbox_min"] = np.minimum(m["bbox_min"], p)
        m["bbox_max"] = np.maximum(m["bbox_max"], p)
        m["last_draw_elapsed"] = elapsed
        if m["last_point"] is not None:
            delta = p - m["last_point"]
            dist = float(np.linalg.norm(delta))
            m["total_distance"] += dist
            dt = max(1e-3, elapsed - m["last_metric_ts"])
            speed = dist / dt
            m["max_speed"] = max(m["max_speed"], speed)
            m["avg_speed_sum"] += speed
            m["avg_speed_count"] += 1
            if m["last_vector"] is not None and dist > 1e-4:
                v = delta / (dist + 1e-6)
                angle = float(np.dot(v, m["last_vector"]))
                if angle < 0.6:
                    m["direction_changes"] += 1
                if angle < 0.2:  # very sharp turn → trigger color flash
                    self.live_sharp_flash_until = elapsed + 0.15
                m["last_vector"] = v
            elif dist > 1e-4:
                m["last_vector"] = delta / (dist + 1e-6)
        m["last_point"] = p
        m["last_metric_ts"] = elapsed
        self.metrics_tracker.update_point(point, elapsed)

    def _compute_session_metrics(self) -> Dict[str, object]:
        m = self.metric_state
        avg_speed = m["avg_speed_sum"] / max(1, m["avg_speed_count"])
        density_v = m["total_points"] / max(0.1, m["active_draw_time"])
        box = m["bbox_max"] - m["bbox_min"]
        expansion_area = float(box[0] * box[1])
        energy = "low" if avg_speed < 0.03 else "medium" if avg_speed < 0.08 else "high"
        smoothness = "smooth" if m["direction_changes"] < 18 else "mixed" if m["direction_changes"] < 46 else "jagged"
        density = "sparse" if density_v < 55 else "moderate" if density_v < 110 else "dense"
        expansion = "contained" if expansion_area < 0.08 else "balanced" if expansion_area < 0.22 else "expansive"
        return {
            "expression_mode": self.expression_mode,
            "stroke_style": self.stroke_style,
            "total_points": int(m["total_points"]),
            "total_strokes": int(max(m["total_strokes"], len(self.completed_strokes))),
            "total_distance": float(m["total_distance"]),
            "average_speed": float(avg_speed),
            "max_speed": float(m["max_speed"]),
            "direction_changes": int(m["direction_changes"]),
            "pause_count": int(m["pause_count"]),
            "active_drawing_time": float(m["active_draw_time"]),
            "movement_energy": energy,
            "smoothness": smoothness,
            "density": density,
            "expansion": expansion,
        }

    def _build_reflection(self, metrics: Dict[str, object]) -> Tuple[str, List[str]]:
        mode = str(metrics.get("expression_mode", "Custom"))
        energy = str(metrics.get("movement_energy", "medium"))
        smoothness = str(metrics.get("smoothness", "mixed"))
        density = str(metrics.get("density", "moderate"))
        expansion = str(metrics.get("expansion", "balanced"))

        if mode == "Overwhelmed" and energy == "high" and smoothness == "jagged":
            text = "Your sculpture became fast, dense, and jagged. That may point to pressure or urgency in this moment."
            q3 = "Does this feel more like stress, frustration, or feeling overloaded?"
        elif mode == "Calm" and smoothness == "smooth" and energy == "low":
            text = "Your sculpture moved slowly and smoothly with softer shifts. This can reflect steadiness or a pull toward quiet."
            q3 = "What helped create that calmer pace for you?"
        elif mode == "Numb" and density == "sparse":
            text = "Your sculpture stayed muted and sparse. Rather than forcing one meaning, this may be a quieter or more distant state."
            q3 = "Does this feel like quiet, tiredness, or distance from the feeling?"
        elif mode == "Hopeful" and expansion == "expansive":
            text = "Your sculpture expanded upward and outward. That can reflect possibility, release, or forward motion."
            q3 = "What part of this feeling do you want to carry forward?"
        else:
            text = (
                f"Your sculpture formed a {density}, {smoothness} pattern with {energy} movement energy. "
                "It reads like a real-time imprint of how your body wanted to express this moment."
            )
            q3 = "What changed most as the sculpture evolved?"

        questions = [
            "What part of the sculpture feels most true to what you were feeling?",
            "If this sculpture had a title, what would you call it?",
            q3,
        ]
        return text, questions

    def _cycle_brush_color(self):
        if self.expression_mode != "custom":
            self.last_snap_label = "Brush color cycling is available in custom mode"
            return
        self.color_index = (self.color_index + 1) % len(self.DRAW_COLORS)
        self.last_snap_label = f"Brush color {self.color_index + 1}"

    def _cycle_object_control_mode(self, direction: int = 1):
        order = ["rotate", "pan", "zoom"]
        current_idx = order.index(self.object_control_mode) if self.object_control_mode in order else 0
        self.object_control_mode = order[(current_idx + direction) % len(order)]
        self.last_snap_label = f"Control mode: {self.object_control_mode}"

    def _clear_canvas(self, label: str, advance_prompt: bool = False):
        had_3d_drawing = self.object_data is not None or bool(self.object_layers) or self.object_mode
        self._save_current_design(auto=True, reason=label)
        self.completed_strokes.clear()
        self.current_stroke.clear()
        self.object_mode = False
        self.object_data = None
        self.object_layers.clear()
        self.layer_capture_mode = False
        self.last_pointer = None
        self.last_snap_label = label
        self.sketch_dirty = False
        self.object_rotation_velocity *= 0.0
        self.object_pan_velocity *= 0.0
        self.object_zoom_velocity = 0.0

        if advance_prompt and had_3d_drawing:
            self._start_reflection()

    def _has_prompt_ready_object(self) -> bool:
        return self.app_state == "reflecting" and (
            self.object_data is not None or bool(self.object_layers) or self.object_mode
        )

    def _finish_prompt_from_gesture(self):
        self.last_snap_label = "Prompt captured from 3D form"
        self.completed_strokes.clear()
        self.current_stroke.clear()
        self.current_stroke_speeds.clear()
        self.last_pointer = None
        self.sketch_dirty = False
        self._finish_reflection()

    def _update_gesture_navigation(self, gesture_features: Dict[str, object], elapsed: float):
        is_open_palm = bool(gesture_features.get("is_open_palm"))
        if self.app_state not in ("summary", "session_summary"):
            self.open_palm_navigation_start = None
            return
        if is_open_palm:
            if self.open_palm_navigation_start is None:
                self.open_palm_navigation_start = elapsed
            elif (
                elapsed - self.open_palm_navigation_start >= 0.9
                and elapsed - self.last_open_palm_navigation >= 1.3
            ):
                self._start_reflection()
                self.last_open_palm_navigation = elapsed
                self.open_palm_navigation_start = None
        else:
            self.open_palm_navigation_start = None

    def _build_object_from_strokes(self) -> bool:
        mask = np.zeros((self.PANEL_HEIGHT, self.WORKSPACE_WIDTH), dtype=np.uint8)
        all_strokes = list(self.completed_strokes)
        if len(self.current_stroke) > 2:
            all_strokes.append({"points": self.current_stroke.copy(), "color": self._active_color()})

        if not all_strokes:
            return False

        for stroke in all_strokes:
            points = self._stroke_to_pixels(stroke["points"], self.WORKSPACE_WIDTH, self.PANEL_HEIGHT)
            if len(points) > 1:
                cv2.polylines(mask, [np.array(points, dtype=np.int32)], False, 255, 14, cv2.LINE_AA)

        mask = cv2.GaussianBlur(mask, (0, 0), 2.0)
        _, mask = cv2.threshold(mask, 18, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        usable = [c for c in contours if cv2.contourArea(c) > 700]
        if not usable:
            return False

        # Build per-color contour groups so brush color changes are preserved in 3D.
        color_masks: Dict[Tuple[int, int, int], np.ndarray] = {}
        for stroke in all_strokes:
            color = tuple(int(v) for v in stroke.get("color", self.DRAW_COLORS[self.color_index]))
            color_mask = color_masks.get(color)
            if color_mask is None:
                color_mask = np.zeros((self.PANEL_HEIGHT, self.WORKSPACE_WIDTH), dtype=np.uint8)
                color_masks[color] = color_mask
            points = self._stroke_to_pixels(stroke["points"], self.WORKSPACE_WIDTH, self.PANEL_HEIGHT)
            if len(points) > 1:
                cv2.polylines(color_mask, [np.array(points, dtype=np.int32)], False, 255, 14, cv2.LINE_AA)

        color_parts: List[Dict[str, object]] = []
        for color, color_mask in color_masks.items():
            local = cv2.GaussianBlur(color_mask, (0, 0), 2.0)
            _, local = cv2.threshold(local, 18, 255, cv2.THRESH_BINARY)
            local = cv2.morphologyEx(local, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8), iterations=2)
            contours, _ = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) <= 700:
                    continue
                epsilon = 0.004 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
                if len(approx) >= 3:
                    color_parts.append({"points": approx.astype(np.float32), "color": color})

        if not color_parts:
            return False

        all_points = np.vstack([part["points"] for part in color_parts])
        center = all_points.mean(axis=0)
        span = np.max(all_points, axis=0) - np.min(all_points, axis=0)
        scale = 1.7 / max(float(np.max(span)), 1.0)
        normalized_parts: List[Dict[str, object]] = []
        for part in color_parts:
            normalized = part["points"].copy()
            normalized[:, 0] = (normalized[:, 0] - center[0]) * scale
            normalized[:, 1] = (center[1] - normalized[:, 1]) * scale
            normalized_parts.append({"points": normalized, "color": part["color"]})

        base_depth = 0.92
        layer = {
            "parts": normalized_parts,
            "depth": float(base_depth),
            "z_offset": 0.0 if not self.object_layers else len(self.object_layers) * 0.26,
        }
        had_existing_layers = bool(self.object_layers)
        if self.object_layers:
            self.object_layers.append(layer)
        else:
            self.object_layers = [layer]

        self.object_data = {"layers": self.object_layers}
        self.object_mode = True
        if not had_existing_layers:
            self.object_rotation = np.array([0.55, -0.2, 0.12], dtype=np.float32)
            # Make the 3D object appear larger immediately after palm-hold build.
            self.object_zoom = 1.55
            self.object_pan = np.array([0.0, 0.0], dtype=np.float32)
        return True

    def _object_color(self) -> Tuple[int, int, int]:
        agitation = self.current_emotional_state["agitation"]
        openness = self.current_emotional_state["openness"]
        chaos = self.current_emotional_state["chaos"]
        withdrawal = self.current_emotional_state["withdrawal"]

        b = int(np.clip(110 + 70 * openness + 80 * chaos, 60, 255))
        g = int(np.clip(90 + 120 * openness - 40 * withdrawal, 50, 255))
        r = int(np.clip(140 + 85 * agitation + 35 * openness - 40 * withdrawal, 60, 255))
        return (b, g, r)

    def _compose_ui(
        self,
        frame: Optional[np.ndarray],
        elapsed: float,
        gesture_features: Optional[Dict[str, object]],
        audio_features: Optional[Dict[str, object]],
    ) -> np.ndarray:
        camera_panel = self._render_camera_panel(frame, gesture_features, elapsed, audio_features)
        workspace_panel = self._render_workspace_panel(elapsed)
        ui = np.hstack([camera_panel, workspace_panel])
        self._draw_control_overlay(ui)
        if self.app_state == "summary":
            self._draw_reflection_overlay(ui)
        elif self.app_state == "session_summary":
            self._draw_reflection_overlay(ui)
            self._draw_session_summary_overlay(ui)
        return ui

    def _render_camera_panel(
        self,
        frame: Optional[np.ndarray],
        gesture_features: Optional[Dict[str, object]],
        elapsed: float,
        audio_features: Optional[Dict[str, object]],
    ) -> np.ndarray:
        if frame is None:
            panel = np.zeros((self.PANEL_HEIGHT, self.CAMERA_WIDTH, 3), dtype=np.uint8)
            cv2.putText(panel, "Camera unavailable", (40, 270), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 2)
        else:
            panel = cv2.resize(frame, (self.CAMERA_WIDTH, self.PANEL_HEIGHT))

        if self.gesture_analyzer and frame is not None:
            self.gesture_analyzer.draw_debug(panel)

        if not self.object_mode:
            self._draw_strokes(panel)
        self._draw_camera_hud(panel, elapsed, gesture_features, audio_features)
        return panel

    def _render_workspace_panel(self, elapsed: float) -> np.ndarray:
        if self.gallery_mode:
            panel = self._render_gallery_panel()
            self._draw_workspace_hud(panel)
            return panel

        if self.object_mode and self.object_data is not None:
            panel = self._render_object_panel(elapsed)
        else:
            panel = self._render_sketch_panel()
        self._draw_workspace_hud(panel)
        return panel

    def _render_gallery_panel(self) -> np.ndarray:
        panel = np.full((self.PANEL_HEIGHT, self.WORKSPACE_WIDTH, 3), self.UI_BG, dtype=np.uint8)
        cv2.putText(panel, "YOUR DESIGNS", (34, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.72, self.UI_TEXT, 2)
        if not self.saved_designs:
            cv2.putText(panel, "No saved designs yet. Press P in canvas view.", (34, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (176, 180, 186), 1)
            return panel

        card_w, card_h = 190, 180
        x0, y0 = 32, 70
        gap_x, gap_y = 34, 24
        for idx, design in enumerate(self.saved_designs[-8:]):
            row = idx // 4
            col = idx % 4
            x = x0 + col * (card_w + gap_x)
            y = y0 + row * (card_h + gap_y)
            cv2.rectangle(panel, (x, y), (x + card_w, y + card_h), self.UI_BORDER, 1, cv2.LINE_AA)
            cv2.putText(panel, design["date"], (x + 14, y + card_h - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.UI_TEXT, 1)
            cv2.putText(panel, design["time"], (x + 14, y + card_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.52, self.UI_TEXT, 1)
            cv2.putText(panel, "*", (x + 128, y + card_h - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, self.UI_ACCENT, 1)
        return panel

    def _render_sketch_panel(self) -> np.ndarray:
        panel = np.full((self.PANEL_HEIGHT, self.WORKSPACE_WIDTH, 3), (17, 20, 28), dtype=np.uint8)
        gradient = np.linspace(0.0, 1.0, self.PANEL_HEIGHT, dtype=np.float32).reshape(-1, 1)
        panel[:, :, 0] = np.clip(20 + gradient * 22, 0, 255).astype(np.uint8)
        panel[:, :, 1] = np.clip(18 + gradient * 16, 0, 255).astype(np.uint8)
        panel[:, :, 2] = np.clip(30 + gradient * 26, 0, 255).astype(np.uint8)
        grid_color = (36, 42, 56)
        for x in range(0, self.WORKSPACE_WIDTH, 48):
            cv2.line(panel, (x, 0), (x, self.PANEL_HEIGHT), grid_color, 1, cv2.LINE_AA)
        for y in range(0, self.PANEL_HEIGHT, 48):
            cv2.line(panel, (0, y), (self.WORKSPACE_WIDTH, y), grid_color, 1, cv2.LINE_AA)
        cv2.rectangle(panel, (70, 110), (self.WORKSPACE_WIDTH - 70, self.PANEL_HEIGHT - 70), (58, 68, 88), 2, cv2.LINE_AA)
        self._draw_strokes(panel)
        return panel

    def _render_object_panel(self, elapsed: float) -> np.ndarray:
        panel = np.full((self.PANEL_HEIGHT, self.WORKSPACE_WIDTH, 3), (15, 18, 25), dtype=np.uint8)
        base = np.linspace(0, 1, self.PANEL_HEIGHT, dtype=np.float32).reshape(-1, 1)
        panel[:, :, 0] = np.clip(22 + base * 18, 0, 255).astype(np.uint8)
        panel[:, :, 1] = np.clip(22 + base * 28, 0, 255).astype(np.uint8)
        panel[:, :, 2] = np.clip(26 + base * 40, 0, 255).astype(np.uint8)
        self._draw_stage(panel)

        surfaces = self._build_projected_surfaces()
        for surface in surfaces:
            if surface.get("convex", True):
                cv2.fillConvexPoly(panel, surface["points"], surface["color"], cv2.LINE_AA)
            else:
                cv2.fillPoly(panel, [surface["points"]], surface["color"], cv2.LINE_AA)
            cv2.polylines(panel, [surface["points"]], True, surface["edge"], 1, cv2.LINE_AA)

        return panel

    def _draw_stage(self, panel: np.ndarray):
        horizon_y = int(self.PANEL_HEIGHT * 0.72)
        for step in range(10):
            y = horizon_y + step * 14
            alpha = max(0.0, 1.0 - step / 10.0)
            color = tuple(int(v) for v in np.array((58, 72, 96)) * alpha)
            cv2.line(panel, (120, y), (self.WORKSPACE_WIDTH - 120, y), color, 1, cv2.LINE_AA)
        cv2.ellipse(panel, (self.WORKSPACE_WIDTH // 2, horizon_y + 10), (180, 36), 0, 0, 360, (40, 46, 58), -1, cv2.LINE_AA)

    def _build_projected_surfaces(self) -> List[Dict[str, object]]:
        surfaces: List[Dict[str, object]] = []
        if self.object_data is None:
            return surfaces

        layers: List[Dict[str, object]] = self.object_data.get("layers", [])

        rot_x, rot_y, rot_z = self.object_rotation
        rx = np.array(
            [[1, 0, 0], [0, np.cos(rot_x), -np.sin(rot_x)], [0, np.sin(rot_x), np.cos(rot_x)]],
            dtype=np.float32,
        )
        ry = np.array(
            [[np.cos(rot_y), 0, np.sin(rot_y)], [0, 1, 0], [-np.sin(rot_y), 0, np.cos(rot_y)]],
            dtype=np.float32,
        )
        rz = np.array(
            [[np.cos(rot_z), -np.sin(rot_z), 0], [np.sin(rot_z), np.cos(rot_z), 0], [0, 0, 1]],
            dtype=np.float32,
        )
        rotation = rz @ ry @ rx
        light_dir = np.array([0.35, -0.45, -1.0], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)

        for layer in layers:
            depth = float(layer["depth"])
            z_offset = float(layer.get("z_offset", 0.0))
            parts: List[Dict[str, object]] = layer.get("parts", [])
            for part in parts:
                contour = part["points"]
                base_color = np.array(part.get("color", self._object_color()), dtype=np.float32)
                front = np.column_stack([contour, np.full(len(contour), depth / 2 + z_offset, dtype=np.float32)])
                back = np.column_stack([contour, np.full(len(contour), -depth / 2 + z_offset, dtype=np.float32)])
                front_rot = front @ rotation.T
                back_rot = back @ rotation.T

                for idx in range(len(contour)):
                    nxt = (idx + 1) % len(contour)
                    quad = np.array([front_rot[idx], front_rot[nxt], back_rot[nxt], back_rot[idx]], dtype=np.float32)
                    normal = np.cross(quad[1] - quad[0], quad[3] - quad[0])
                    normal /= np.linalg.norm(normal) + 1e-6
                    shade = max(0.18, float(np.dot(normal, light_dir) * -1.0))
                    color = np.clip(base_color * (0.55 + 0.55 * shade), 30, 255).astype(np.uint8)
                    edge = np.clip(color * 0.7, 18, 255).astype(np.uint8)
                    surfaces.append(
                        {
                            "points": self._project_points(quad),
                            "depth": float(np.mean(quad[:, 2])),
                            "color": tuple(int(v) for v in color),
                            "edge": tuple(int(v) for v in edge),
                            "convex": True,
                        }
                    )

                front_normal = np.cross(front_rot[1] - front_rot[0], front_rot[2] - front_rot[0])
                front_normal /= np.linalg.norm(front_normal) + 1e-6
                front_shade = max(0.24, float(np.dot(front_normal, light_dir) * -1.0))
                front_color = np.clip(base_color * (0.75 + 0.55 * front_shade), 40, 255).astype(np.uint8)
                surfaces.append(
                    {
                        "points": self._project_points(front_rot),
                        "depth": float(np.mean(front_rot[:, 2])) + 0.002,
                        "color": tuple(int(v) for v in front_color),
                        "edge": tuple(int(v) for v in np.clip(front_color * 0.75, 20, 255).astype(np.uint8)),
                        "convex": False,
                    }
                )

        surfaces.sort(key=lambda item: item["depth"])
        return surfaces

    def _project_points(self, points_3d: np.ndarray) -> np.ndarray:
        points = points_3d.copy()
        points[:, 2] += 4.0
        focal = 340.0 * self.object_zoom
        x = (points[:, 0] / points[:, 2]) * focal + self.WORKSPACE_WIDTH / 2 + self.object_pan[0] * 220.0
        y = (points[:, 1] / points[:, 2]) * focal + self.PANEL_HEIGHT / 2 + self.object_pan[1] * 180.0
        return np.column_stack([x, y]).astype(np.int32)

    def _draw_strokes(self, panel: np.ndarray):
        for stroke in self.completed_strokes:
            points = self._stroke_to_pixels(stroke["points"], panel.shape[1], panel.shape[0])
            if len(points) > 1:
                self._draw_stroke_with_glow(panel, points, stroke["color"], 4)

        if len(self.current_stroke) > 1:
            points = self._stroke_to_pixels(self.current_stroke, panel.shape[1], panel.shape[0])
            self._draw_stroke_with_glow(panel, points, self._active_color(), 5)

        if self.last_pointer is not None and panel.shape[1] == self.CAMERA_WIDTH:
            pointer = self._norm_to_pixel(self.last_pointer, panel.shape[1], panel.shape[0])
            cv2.circle(panel, pointer, 7, self._active_color(), -1, cv2.LINE_AA)

    def _draw_stroke_with_glow(self, panel: np.ndarray, points: List[Tuple[int, int]], color: Tuple[int, int, int], thickness: int):
        poly = np.array(points, dtype=np.int32)
        mode_cfg = EXPRESSION_MODES.get(self.expression_mode, EXPRESSION_MODES["custom"])
        glow = float(mode_cfg.glow)
        thick_scale = float(mode_cfg.thickness)
        style = self.stroke_style.lower()
        base_t = max(1, int(thickness * thick_scale))
        glow_color = tuple(int(min(255, c * (0.45 + 0.2 * glow) + 70)) for c in color)

        if style == "thread":
            offsets = [(-2, -1), (0, 0), (2, 1)]
            for ox, oy in offsets:
                shifted = poly + np.array([ox, oy], dtype=np.int32)
                cv2.polylines(panel, [shifted], False, glow_color, base_t + 2, cv2.LINE_AA)
                cv2.polylines(panel, [shifted], False, color, 1, cv2.LINE_AA)
        elif style == "ribbon":
            cv2.polylines(panel, [poly], False, glow_color, base_t + 10, cv2.LINE_AA)
            cv2.polylines(panel, [poly], False, color, base_t + 3, cv2.LINE_AA)
        elif style == "glass":
            overlay = panel.copy()
            cv2.polylines(overlay, [poly], False, (240, 230, 220), base_t + 8, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.28, panel, 0.72, 0, panel)
            cv2.polylines(panel, [poly], False, color, max(1, base_t), cv2.LINE_AA)
        elif style == "smoke":
            for p in points[::max(1, len(points) // 16)]:
                cv2.circle(panel, p, 5 + (hash((p[0], p[1])) % 5), glow_color, -1, cv2.LINE_AA)
            cv2.polylines(panel, [poly], False, color, max(1, base_t), cv2.LINE_AA)
        elif style == "crystal":
            cv2.polylines(panel, [poly], False, glow_color, base_t + 5, cv2.LINE_AA)
            cv2.polylines(panel, [poly], False, color, max(1, base_t), cv2.LINE_AA)
            for i in range(1, len(points), 3):
                p = points[i]
                cv2.line(panel, p, (p[0] + 4, p[1] - 6), glow_color, 1, cv2.LINE_AA)
        elif style == "spark":
            cv2.polylines(panel, [poly], False, color, max(1, base_t - 1), cv2.LINE_AA)
            for p in points[::max(1, len(points) // 12)]:
                cv2.circle(panel, p, 2, (255, 235, 180), -1, cv2.LINE_AA)
        elif style == "ink":
            ink = tuple(int(c * 0.65) for c in color)
            cv2.polylines(panel, [poly], False, ink, base_t + 8, cv2.LINE_AA)
            cv2.polylines(panel, [poly], False, color, base_t + 2, cv2.LINE_AA)
        else:  # Balloon/default
            cv2.polylines(panel, [poly], False, glow_color, base_t + 8, cv2.LINE_AA)
            cv2.polylines(panel, [poly], False, color, base_t, cv2.LINE_AA)

    def _stroke_to_pixels(self, stroke: List[Tuple[float, float]], width: int, height: int) -> List[Tuple[int, int]]:
        return [self._norm_to_pixel(point, width, height) for point in stroke]

    def _norm_to_pixel(self, point: Tuple[float, float], width: int, height: int) -> Tuple[int, int]:
        return (int(point[0] * width), int(point[1] * height))

    def _draw_camera_hud(
        self,
        panel: np.ndarray,
        elapsed: float,
        gesture_features: Optional[Dict[str, object]],
        audio_features: Optional[Dict[str, object]],
    ):
        overlay = panel.copy()
        cv2.rectangle(overlay, (0, 0), (self.CAMERA_WIDTH, 110), (22, 24, 30), -1)
        cv2.addWeighted(overlay, 0.52, panel, 0.48, 0, panel)
        cv2.putText(panel, "MINDSCULPT", (24, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, self.UI_TEXT, 2)
        cv2.putText(panel, "Turn feeling into form.", (170, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 198, 212), 1)
        cv2.putText(panel, f"T {elapsed:05.1f}s", (520, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.58, self.UI_TEXT, 1)
        cv2.putText(panel, f"Mode {self.expression_mode} | Style {self.stroke_style}", (640, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.52, self.UI_TEXT, 1)
        cv2.putText(panel, "Creative reflection tool only. Not diagnosis, therapy, or medical advice.", (420, 93), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (198, 204, 214), 1)

        for idx, color in enumerate(self.DRAW_COLORS):
            x = 24 + idx * 32
            thickness = -1 if idx == self.color_index else 2
            cv2.circle(panel, (x, 120), 11, color, thickness, cv2.LINE_AA)
            if idx != self.color_index:
                cv2.circle(panel, (x, 120), 11, (240, 240, 240), 1, cv2.LINE_AA)

        if gesture_features:
            label = str(gesture_features.get("hand_state", "tracking")).replace("_", " ").title()
            cv2.putText(panel, label, (190, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 240, 180), 2)

        if time.time() < self.snap_flash_until:
            cv2.rectangle(panel, (0, 0), (self.CAMERA_WIDTH, self.PANEL_HEIGHT), (255, 255, 255), 12)

    def _draw_workspace_hud(self, panel: np.ndarray):
        overlay = panel.copy()
        cv2.rectangle(overlay, (0, 0), (self.WORKSPACE_WIDTH, 150), (14, 16, 22), -1)
        cv2.addWeighted(overlay, 0.5, panel, 0.5, 0, panel)

        if self.gallery_mode:
            cv2.putText(panel, "ALL DESIGNS", (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)
            cv2.putText(panel, self.last_snap_label, (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (210, 210, 210), 1)
            cv2.putText(panel, "Press V to go back to canvas", (24, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (195, 215, 240), 1)
            return

        status_y = 92
        if self.current_prompt and self.app_state in ("reflecting", "summary"):
            prompt_text = self.current_prompt["text"]
            n_total = len(self.prompts_queue)
            counter_label = f"Prompt {self.prompt_number} of {n_total}"
            prompt_lines = self._wrap_text(prompt_text, 34)
            y = 36
            for line in prompt_lines[:2]:
                cv2.putText(panel, line, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.82, self.UI_ACCENT, 2)
                y += 28
            cv2.putText(panel, counter_label, (24, y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 200, 220), 1)
            status_y = y + 28
        elif self.layer_capture_mode:
            cv2.putText(panel, "LAYER DRAW MODE", (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)
        elif self.object_mode:
            cv2.putText(panel, "YOUR DESIGN", (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)
        else:
            cv2.putText(panel, "CANVAS", (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)

        for idx, line in enumerate(self._wrap_text(self.last_snap_label, 56)[:2]):
            cv2.putText(panel, line, (24, status_y + idx * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (195, 215, 240), 1)

        if self.object_mode and not self.gallery_mode:
            cv2.putText(panel, f"Mode: {self.object_control_mode.upper()} | Layers: {len(self.object_layers)}", (640, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, self.UI_TEXT, 1)

        return

        if self.gallery_mode:
            cv2.putText(panel, "ALL DESIGNS", (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)
            cv2.putText(panel, self.last_snap_label, (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (210, 210, 210), 1)
            cv2.putText(panel, "Press V to go back to canvas", (24, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (195, 215, 240), 1)
            return

        # Prompt card — show the current creative prompt prominently
        if self.current_prompt and self.app_state in ("reflecting", "summary"):
            prompt_text = self.current_prompt["text"]
            n_total = len(self.prompts_queue)
            counter_label = f"Prompt {self.prompt_number} of {n_total}"

            # Prompt text in accent colour — big and clear
            cv2.putText(panel, prompt_text, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.95, self.UI_ACCENT, 2)
            cv2.putText(panel, counter_label, (24, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 200, 220), 1)
        elif self.layer_capture_mode:
            cv2.putText(panel, "LAYER DRAW MODE", (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)
        elif self.object_mode:
            cv2.putText(panel, "YOUR DESIGN", (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)
        else:
            cv2.putText(panel, "CANVAS", (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)

        cv2.putText(panel, self.last_snap_label, (24, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (195, 215, 240), 1)

        if self.object_mode and not self.gallery_mode:
            cv2.putText(panel, f"Mode: {self.object_control_mode.upper()} | Layers: {len(self.object_layers)}", (640, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, self.UI_TEXT, 1)

        # Mood bars removed from workspace view to keep 3D visualization focused on geometry.

    def _draw_button(self, panel: np.ndarray, rect: Tuple[int, int, int, int], label: str):
        x, y, w, h = rect
        cv2.rectangle(panel, (x, y), (x + w, y + h), self.UI_BORDER, 1, cv2.LINE_AA)
        cv2.putText(panel, label, (x + 10, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, self.UI_TEXT, 1)

    def _draw_control_overlay(self, ui: np.ndarray):
        overlay = ui.copy()
        cv2.rectangle(overlay, (14, 12), (954, 136), (24, 28, 36), -1)
        cv2.addWeighted(overlay, 0.55, ui, 0.45, 0, ui)
        self._draw_button(ui, self.ui_buttons["start"], "Start Reflection")
        self._draw_button(ui, self.ui_buttons["finish"], "Finish Reflection")
        self._draw_button(ui, self.ui_buttons["reset"], "Reset Sculpture")
        self._draw_button(ui, self.ui_buttons["mode_prev"], "<")
        self._draw_button(ui, self.ui_buttons["mode_next"], ">")
        self._draw_button(ui, self.ui_buttons["style_prev"], "<")
        self._draw_button(ui, self.ui_buttons["style_next"], ">")
        cv2.putText(ui, f"Expression Mode: {self.expression_mode}", (676, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.52, self.UI_TEXT, 1)
        cv2.putText(ui, f"Stroke Style: {self.stroke_style}", (676, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.52, self.UI_TEXT, 1)
        context = self.user_context_text if self.user_context_text else "Optional: What were you trying to express? (press E to edit)"
        prefix = "Context* " if self.editing_context else "Context "
        cv2.putText(ui, self._wrap_text(prefix + context, 70)[0], (980, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.46, self.UI_TEXT, 1)

    def _draw_landing_overlay(self, ui: np.ndarray):
        overlay = ui.copy()
        cv2.rectangle(overlay, (220, 150), (1700, 500), (16, 20, 28), -1)
        cv2.addWeighted(overlay, 0.74, ui, 0.26, 0, ui)
        cv2.putText(ui, "MindSculpt", (280, 220), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (245, 245, 245), 3)
        cv2.putText(ui, "Turn feeling into form.", (282, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (213, 216, 224), 2)
        cv2.putText(ui, "Use your hand to create a living 3D expression of what you're feeling.", (282, 318), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (205, 210, 218), 1)
        cv2.putText(ui, "This is not a diagnosis or therapy tool. It is a creative reflection space.", (282, 352), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (205, 210, 218), 1)
        cv2.putText(ui, "MindSculpt is a reflective creative tool. It does not diagnose, treat, or replace professional care.", (282, 392), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (190, 198, 208), 1)

    def _draw_reflection_overlay(self, ui: np.ndarray):
        overlay = ui.copy()
        cv2.rectangle(overlay, (1080, 140), (1880, 520), (18, 22, 30), -1)
        cv2.addWeighted(overlay, 0.78, ui, 0.22, 0, ui)
        cv2.putText(ui, "Reflection Panel", (1112, 176), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (236, 236, 236), 2)
        y = 208
        for line in self._reflection_lines():
            cv2.putText(ui, line, (1112, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 214, 222), 1)
            y += 24

    def _draw_session_summary_overlay(self, ui: np.ndarray):
        """Full-session pattern summary shown after all prompts are completed."""
        overlay = ui.copy()
        cv2.rectangle(overlay, (200, 140), (1720, 540), (12, 16, 24), -1)
        cv2.addWeighted(overlay, 0.85, ui, 0.15, 0, ui)

        # Title
        cv2.putText(ui, "SESSION SUMMARY", (240, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.9, self.UI_ACCENT, 2)
        cv2.line(ui, (240, 196), (1700, 196), self.UI_BORDER, 1, cv2.LINE_AA)

        # Per-prompt recap (left column)
        y = 225
        cv2.putText(ui, "Prompts completed:", (240, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 200, 220), 1)
        y += 24
        for entry in self.completed_prompts:
            p_text = entry["prompt"].get("text", "")
            energy = entry["metrics"].get("movementEnergy", "-")
            smooth = entry["metrics"].get("smoothness", "-")
            line = f"  {p_text}  [{energy} energy, {smooth}]"
            cv2.putText(ui, line, (240, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, self.UI_TEXT, 1)
            y += 22

        # Overall pattern (right / below)
        y += 14
        cv2.putText(ui, self.session_summary_title, (240, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 240), 2)
        y += 28
        for line in self._wrap_text(self.session_summary_text, 90):
            cv2.putText(ui, line, (240, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 214, 222), 1)
            y += 22

        # Footer hint
        cv2.putText(
            ui,
            "MindSculpt is a creative reflection tool. It does not diagnose, treat, or replace professional care.",
            (240, 510),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 168, 180), 1,
        )
        cv2.putText(ui, "Press S to start a new session.", (240, 530), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.UI_ACCENT, 1)

    def _reflection_lines(self) -> List[str]:
        data = self.session_summary_data or {}
        lines = [
            f"Mode: {data.get('expressionMode', self.expression_mode)}",
            f"Style: {data.get('strokeStyle', self.stroke_style)}",
            f"Movement Energy: {data.get('movementEnergy', '-')}",
            f"Smoothness: {data.get('smoothness', '-')}",
            f"Density: {data.get('density', '-')}",
            f"Expansion: {data.get('expansion', '-')}",
            f"Fragmentation: {data.get('fragmentation', '-')}",
            f"Pace Pattern: {data.get('pacePattern', '-')}",
            f"Strokes: {data.get('totalStrokes', 0)} | Points: {data.get('totalPoints', 0)}",
            "",
            "Reflection:",
        ]
        if self.reflection_text:
            for chunk in self._wrap_text(self.reflection_text, 64):
                lines.append(chunk)
        if self.reflection_questions:
            lines.append("")
            lines.append("Questions:")
            for q in self.reflection_questions[:3]:
                for chunk in self._wrap_text(f"- {q}", 62):
                    lines.append(chunk)
        return lines

    def _wrap_text(self, text: str, width: int) -> List[str]:
        words = text.split()
        if not words:
            return [""]
        lines: List[str] = []
        current = words[0]
        for w in words[1:]:
            if len(current) + 1 + len(w) <= width:
                current += " " + w
            else:
                lines.append(current)
                current = w
        lines.append(current)
        return lines

    def _draw_state_bars(self, panel: np.ndarray, start_y: int):
        labels = [
            ("Agitation", self.current_emotional_state["agitation"], (93, 147, 255)),
            ("Openness", self.current_emotional_state["openness"], (114, 216, 172)),
            ("Chaos", self.current_emotional_state["chaos"], (255, 183, 94)),
            ("Withdrawal", self.current_emotional_state["withdrawal"], (192, 142, 255)),
        ]

        for idx, (label, value, color) in enumerate(labels):
            y = start_y + idx * 28
            cv2.putText(panel, label, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (220, 220, 220), 2)
            cv2.rectangle(panel, (170, y - 16), (470, y - 4), (55, 60, 72), -1)
            cv2.rectangle(panel, (170, y - 16), (170 + int(300 * value), y - 4), color, -1)
            cv2.putText(panel, f"{value:.2f}", (480, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)

    def _handle_keyboard(self) -> bool:
        key = cv2.waitKey(1) & 0xFF
        if key == 255:
            return True

        if self.editing_context:
            if key in (13, 27):  # enter/esc
                self.editing_context = False
            elif key in (8, 127):
                self.user_context_text = self.user_context_text[:-1]
            elif 32 <= key <= 126 and len(self.user_context_text) < 180:
                self.user_context_text += chr(key)
            return True

        if key in (ord("q"), 27):
            self.running = False
            return False

        if key in (ord("s"), ord("S")):
            self._start_reflection()
            return True

        if key in (ord("n"), ord("N")):
            # Advance to the next prompt (same as S when viewing a reflection)
            if self.app_state in ("summary", "session_summary"):
                self._start_reflection()
            return True

        if key in (ord("f"), ord("F")):
            self._finish_reflection()
            return True

        if key in (ord("e"), ord("E")):
            self.editing_context = True
            return True

        if key == ord("["):
            self._cycle_expression_mode(-1)
            return True
        if key == ord("]"):
            self._cycle_expression_mode(1)
            return True
        if key == ord(";"):
            self._cycle_stroke_style(-1)
            return True
        if key == ord("'"):
            self._cycle_stroke_style(1)
            return True

        if key in (ord("c"), ord("C")):
            self._clear_canvas("Canvas cleared")
            return True

        if key in (ord("v"), ord("V")):
            self.gallery_mode = not self.gallery_mode
            self.last_snap_label = "Viewing designs" if self.gallery_mode else "Returned to canvas"
            return True

        if key in (ord("p"), ord("P")):
            self.last_snap_label = "Start with S, finish with F, reset with C"
            return True

        if key in (32, 13):
            if self._build_object_from_strokes():
                self.snap_flash_until = time.time() + 0.4
                self.last_snap_label = "Frozen from keyboard"
                self.sketch_dirty = False
            else:
                self.last_snap_label = "Draw more before freezing"
            return True

        if key in (ord("r"), ord("R")) and self.object_mode:
            self.object_rotation = np.array([0.55, -0.2, 0.12], dtype=np.float32)
            self.object_zoom = 1.0
            self.object_pan = np.array([0.0, 0.0], dtype=np.float32)
            self.object_rotation_velocity *= 0.0
            self.object_pan_velocity *= 0.0
            self.object_zoom_velocity = 0.0
            return True

        return True

    def _save_current_design(self, auto: bool = False, reason: str = ""):
        has_anything = bool(self.completed_strokes or len(self.current_stroke) > 1 or self.object_mode or self.object_layers)
        if not has_anything:
            if not auto:
                self.last_snap_label = "Nothing to save yet"
            return

        now = time.localtime()
        stamp = time.strftime("%Y%m%d_%H%M%S", now)
        workspace_panel = self._render_object_panel(0.0) if self.object_mode and self.object_data is not None else self._render_sketch_panel()
        image_path = self.export_dir / f"{stamp}.png"
        meta_path = self.export_dir / f"{stamp}.json"
        cv2.imwrite(str(image_path), workspace_panel)

        metadata = {
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S", now),
            "auto_saved": bool(auto),
            "reason": reason,
            "stroke_count": len(self.completed_strokes),
            "layer_count": len(self.object_layers),
            "object_mode": bool(self.object_mode),
            "brush_color_index": int(self.color_index),
            "brush_color_bgr": list(self.DRAW_COLORS[self.color_index]),
            "expression_mode": self.expression_mode,
            "stroke_style": self.stroke_style,
            "summary_metrics": self.session_summary_data,
        }
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        entry = {
            "date": time.strftime("%B %d", now).upper(),
            "time": time.strftime("%I:%M %p", now).lstrip("0"),
            "path": str(image_path),
        }
        self.saved_designs.append(entry)
        action = "Auto-saved" if auto else "Saved"
        self.last_snap_label = f"{action} design {len(self.saved_designs)}"

    def _end_session(self):
        elapsed = time.time() - self.session_start_time if self.session_start_time else 0.0
        self.running = False

        if self.cap:
            self.cap.release()
        if not self.headless:
            cv2.destroyAllWindows()

        print("\n" + "=" * 56)
        print("Session Summary")
        print("=" * 56)
        if self.session_summary_data:
            print(f"Duration: {elapsed:.1f}s")
            print(f"Mode: {self.session_summary_data.get('expressionMode')} | Style: {self.session_summary_data.get('strokeStyle')}")
            print(f"Energy: {self.session_summary_data.get('movementEnergy')} | Smoothness: {self.session_summary_data.get('smoothness')}")
            print(f"Density: {self.session_summary_data.get('density')} | Expansion: {self.session_summary_data.get('expansion')}")
            print("\n--- Reflection ---")
            print(self.reflection_text or "No reflection generated.")
            for q in self.reflection_questions[:2]:
                print(q)
        else:
            print("No reflection session started.")

        print("=" * 56)
        print("Session saved.")
        print("=" * 56)


def main():
    parser = argparse.ArgumentParser(description="MindSculpt - live air-canvas drawing")
    parser.add_argument("--no-camera", action="store_true", help="Disable camera input")
    parser.add_argument("--headless", action="store_true", help="Run without the live display window")
    parser.add_argument(
        "--duration",
        type=int,
        default=0,
        help="Optional auto-stop duration in seconds. Use 0 to run until you quit.",
    )
    args = parser.parse_args()

    MindSculptApp.SESSION_DURATION = max(0, args.duration)
    app = MindSculptApp(
        use_camera=not args.no_camera,
        headless=args.headless,
    )
    app.start()


if __name__ == "__main__":
    main()
