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

from audio_analyzer import AudioAnalyzer
from claude_integration import ClaudeIntegration
from emotion_fusion import EmotionFusion
from gesture_analyzer import GestureAnalyzer
from session_manager import SessionManager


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
        use_audio: bool = True,
        api_key: str = None,
        headless: bool = False,
    ):
        self.use_camera = use_camera
        self.use_audio = use_audio
        self.headless = headless

        self.gesture_analyzer = GestureAnalyzer() if use_camera else None
        self.audio_analyzer = AudioAnalyzer() if use_audio else None
        self.emotion_fusion = EmotionFusion()
        self.session_manager = SessionManager()
        self.claude = ClaudeIntegration(api_key=api_key)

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
        self.current_emotional_state = {
            "agitation": 0.0,
            "openness": 0.5,
            "chaos": 0.0,
            "withdrawal": 0.0,
        }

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

    def start(self):
        print("=" * 56)
        print("MindSculpt Air Canvas")
        print("=" * 56)
        print("Left: camera drawing. Right: sketch/object workspace. Point draws, thumbs-up starts fresh, open palm 3s builds 3D, pinch manipulates.")

        if self.use_audio and self.audio_analyzer:
            self.audio_analyzer.start()
            if self.audio_analyzer.stream:
                print("Audio capture started")

        self.session_manager.start_session()
        self.session_start_time = time.time()
        self.running = True

        if not self.headless:
            cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)

        self._main_loop()

    def _main_loop(self):
        while self.running:
            loop_start = time.time()
            elapsed = loop_start - self.session_start_time
            delta_time = max(1e-3, loop_start - self.last_frame_time)
            self.last_frame_time = loop_start

            if self.SESSION_DURATION and elapsed >= self.SESSION_DURATION:
                print("\nConfigured session duration reached.")
                break

            frame = self._read_frame()
            gesture_features = None
            if frame is not None and self.gesture_analyzer:
                gesture_features = self.gesture_analyzer.process_frame(frame, elapsed)

            audio_features = None
            if self.use_audio and self.audio_analyzer:
                audio_features = self.audio_analyzer.process_audio()

            if gesture_features or audio_features:
                self._update_emotional_state(gesture_features, audio_features)

            if gesture_features:
                self._update_drawing(gesture_features)
                self._update_object_interaction(gesture_features, elapsed)
            self._apply_object_dynamics()
            self.session_manager.take_snapshot(self.current_emotional_state, elapsed)

            if not self.headless:
                ui_frame = self._compose_ui(frame, elapsed, gesture_features, audio_features)
                cv2.imshow(self.WINDOW_NAME, ui_frame)
                if cv2.getWindowProperty(self.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    self.running = False
                    break
                if not self._handle_keyboard():
                    break

            if elapsed - self.last_stats_time >= 1.0:
                mode = "object" if self.object_mode else "drawing"
                print(
                    f"Live state | A={self.current_emotional_state['agitation']:.2f} "
                    f"O={self.current_emotional_state['openness']:.2f} "
                    f"C={self.current_emotional_state['chaos']:.2f} "
                    f"W={self.current_emotional_state['withdrawal']:.2f} "
                    f"| strokes={len(self.completed_strokes)} | mode={mode} | t={elapsed:.0f}s"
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

    def _update_emotional_state(self, gesture_features: Optional[Dict], audio_features: Optional[Dict]):
        gesture_base = gesture_features or {
            "velocity": 0.0,
            "openness": 0.5,
            "jerkiness": 0.0,
            "symmetry": 1.0,
        }
        audio_base = audio_features or {
            "pitch_variance": 0.0,
            "energy": 0.0,
            "speech_rate": 0.0,
            "silence_ratio": 1.0,
            "mfccs": np.zeros(10),
        }

        if self.gesture_analyzer:
            gesture_base = {**gesture_base, **self.gesture_analyzer.get_smoothed_features()}
        if self.audio_analyzer:
            smoothed_audio = self.audio_analyzer.get_smoothed_features()
            audio_base = {**audio_base, **smoothed_audio}

        self.current_emotional_state = self.emotion_fusion.predict_from_dict(gesture_base, audio_base)

    def _update_drawing(self, gesture_features: Dict[str, object]):
        if self.object_mode:
            if self.current_stroke:
                self.current_stroke.clear()
            self.last_pointer = None
            return

        pointer_norm = gesture_features.get("pointer_norm")
        is_drawing = bool(gesture_features.get("is_drawing")) and pointer_norm is not None

        if is_drawing:
            point = (float(pointer_norm[0]), float(pointer_norm[1]))
            if not self.current_stroke:
                self.current_stroke.append(point)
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
            self.sketch_dirty = True
            self.last_pointer = point
            return

        if len(self.current_stroke) > 2:
            self.completed_strokes.append(
                {
                    "points": self.current_stroke.copy(),
                    "color": self.DRAW_COLORS[self.color_index],
                }
            )
            self.sketch_dirty = True
        self.current_stroke.clear()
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
            if self.fist_start_time is None:
                self.fist_start_time = elapsed
            elif elapsed - self.fist_start_time >= 1.6 and elapsed - self.last_fist_clear_time >= 1.5:
                self._clear_canvas("Fist hold cleared canvas")
                self.last_fist_clear_time = elapsed
                self.fist_start_time = None
            return
        else:
            self.fist_start_time = None

        if is_open_palm:
            if self.open_palm_start_time is None:
                self.open_palm_start_time = elapsed
            elif elapsed - self.open_palm_start_time >= 3.0 and elapsed - self.last_open_palm_freeze >= 1.5:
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
                            self.last_snap_label = "Open palm built 3D object"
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
                    self.last_snap_label = "Draw a layer first, then hold open palm 3s"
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

    def _cycle_brush_color(self):
        self.color_index = (self.color_index + 1) % len(self.DRAW_COLORS)
        self.last_snap_label = f"Brush color {self.color_index + 1}"

    def _cycle_object_control_mode(self, direction: int = 1):
        order = ["rotate", "pan", "zoom"]
        current_idx = order.index(self.object_control_mode) if self.object_control_mode in order else 0
        self.object_control_mode = order[(current_idx + direction) % len(order)]
        self.last_snap_label = f"Control mode: {self.object_control_mode}"

    def _clear_canvas(self, label: str):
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

    def _build_object_from_strokes(self) -> bool:
        mask = np.zeros((self.PANEL_HEIGHT, self.WORKSPACE_WIDTH), dtype=np.uint8)
        all_strokes = list(self.completed_strokes)
        if len(self.current_stroke) > 2:
            all_strokes.append({"points": self.current_stroke.copy(), "color": self.DRAW_COLORS[self.color_index]})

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
        return np.hstack([camera_panel, workspace_panel])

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
            self._draw_stroke_with_glow(panel, points, self.DRAW_COLORS[self.color_index], 5)

        if self.last_pointer is not None and panel.shape[1] == self.CAMERA_WIDTH:
            pointer = self._norm_to_pixel(self.last_pointer, panel.shape[1], panel.shape[0])
            cv2.circle(panel, pointer, 7, self.DRAW_COLORS[self.color_index], -1, cv2.LINE_AA)

    def _draw_stroke_with_glow(self, panel: np.ndarray, points: List[Tuple[int, int]], color: Tuple[int, int, int], thickness: int):
        poly = np.array(points, dtype=np.int32)
        glow_color = tuple(int(min(255, c * 0.55 + 75)) for c in color)
        cv2.polylines(panel, [poly], False, glow_color, thickness + 8, cv2.LINE_AA)
        cv2.polylines(panel, [poly], False, color, thickness, cv2.LINE_AA)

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
        cv2.putText(panel, "MADE WITH CLAUDE CODE", (24, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, self.UI_TEXT, 1)
        cv2.putText(panel, " ", (250, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, self.UI_ACCENT, 1)
        self._draw_button(panel, (24, 46, 140, 34), "SAVE DRAWING (P)")
        self._draw_button(panel, (176, 46, 140, 34), "CLEAR (C)")
        self._draw_button(panel, (328, 46, 170, 34), "VIEW DESIGNS (V)")
        cv2.putText(panel, f"T {elapsed:05.1f}s", (520, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.58, self.UI_TEXT, 1)
        cv2.putText(panel, "Open palm 3s = 3D/layer", (640, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.54, self.UI_TEXT, 1)
        cv2.putText(panel, "Thumbs up hold: switch color/mode (2 hands = reverse mode)", (420, 93), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (198, 204, 214), 1)

        for idx, color in enumerate(self.DRAW_COLORS):
            x = 24 + idx * 32
            thickness = -1 if idx == self.color_index else 2
            cv2.circle(panel, (x, 120), 11, color, thickness, cv2.LINE_AA)
            if idx != self.color_index:
                cv2.circle(panel, (x, 120), 11, (240, 240, 240), 1, cv2.LINE_AA)

        if gesture_features:
            label = str(gesture_features.get("hand_state", "tracking")).replace("_", " ").title()
            cv2.putText(panel, label, (190, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 240, 180), 2)

        if audio_features:
            snap_strength = float(audio_features.get("snap_strength", 0.0))
            cv2.putText(panel, f"Audio transient {snap_strength:.2f}", (350, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (195, 220, 255), 2)

        if time.time() < self.snap_flash_until:
            cv2.rectangle(panel, (0, 0), (self.CAMERA_WIDTH, self.PANEL_HEIGHT), (255, 255, 255), 12)

    def _draw_workspace_hud(self, panel: np.ndarray):
        overlay = panel.copy()
        cv2.rectangle(overlay, (0, 0), (self.WORKSPACE_WIDTH, 110), (14, 16, 22), -1)
        cv2.addWeighted(overlay, 0.5, panel, 0.5, 0, panel)

        title = "YOUR DESIGN" if self.object_mode else "CANVAS"
        if self.gallery_mode:
            title = "ALL DESIGNS"
        elif self.layer_capture_mode:
            title = "LAYER DRAW MODE"
        subtitle = self.last_snap_label
        controls = "Gesture-first: thumbs up cycles control mode, pinch manipulates, fist hold clears."
        if not self.object_mode:
            controls = "Point draws, thumbs up hold cycles color, open palm 3s builds 3D/layer."
        if self.gallery_mode:
            controls = "Press V to go back to canvas"

        cv2.putText(panel, title, (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)
        cv2.putText(panel, subtitle, (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (210, 210, 210), 2)
        cv2.putText(panel, controls, (24, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (195, 215, 240), 1)
        if self.object_mode and not self.gallery_mode:
            cv2.putText(panel, f"Mode: {self.object_control_mode.upper()} | Layers: {len(self.object_layers)}", (640, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, self.UI_TEXT, 1)

        # Mood bars removed from workspace view to keep 3D visualization focused on geometry.

    def _draw_button(self, panel: np.ndarray, rect: Tuple[int, int, int, int], label: str):
        x, y, w, h = rect
        cv2.rectangle(panel, (x, y), (x + w, y + h), self.UI_BORDER, 1, cv2.LINE_AA)
        cv2.putText(panel, label, (x + 10, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, self.UI_TEXT, 1)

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

        if key in (ord("q"), 27):
            self.running = False
            return False

        # Keyboard is intentionally minimized; gestures are the primary controls.
        if key in (ord("c"), ord("C")):
            self._clear_canvas("Canvas cleared")
            return True

        if key in (ord("v"), ord("V")):
            self.gallery_mode = not self.gallery_mode
            self.last_snap_label = "Viewing designs" if self.gallery_mode else "Returned to canvas"
            return True

        if key in (ord("p"), ord("P")):
            self.last_snap_label = "Save is automatic on full clear"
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
        if self.use_audio and self.audio_analyzer:
            self.audio_analyzer.stop()
        if not self.headless:
            cv2.destroyAllWindows()

        summary = self.session_manager.end_session(self.current_emotional_state, duration=elapsed)
        arc_data = self.session_manager.get_session_arc_data()

        print("\n" + "=" * 56)
        print("Session Summary")
        print("=" * 56)
        print(f"Duration: {summary.duration:.1f}s")
        print(f"Trend: {summary.trend}")
        print(
            f"Final state: agitation={summary.end_agitation:.2f}, openness={summary.end_openness:.2f}, "
            f"chaos={summary.end_chaos:.2f}, withdrawal={summary.end_withdrawal:.2f}"
        )

        print("\n--- Claude's Reflection ---")
        if self.claude.is_available():
            response = self.claude.reflect_on_session(arc_data, summary.to_dict())
            print(response.reflection)
            print(response.question)
            summary.reflection = response.reflection
            summary.question = response.question
        else:
            print("Claude API not available. Configure ANTHROPIC_API_KEY for reflections.")

        print("=" * 56)
        print("Session saved.")
        print("=" * 56)


def main():
    parser = argparse.ArgumentParser(description="MindSculpt - live air-canvas drawing")
    parser.add_argument("--no-camera", action="store_true", help="Disable camera input")
    parser.add_argument("--no-audio", action="store_true", help="Disable audio input")
    parser.add_argument("--headless", action="store_true", help="Run without the live display window")
    parser.add_argument("--api-key", type=str, help="Anthropic API key for Claude")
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
        use_audio=not args.no_audio,
        api_key=args.api_key,
        headless=args.headless,
    )
    app.start()


if __name__ == "__main__":
    main()
