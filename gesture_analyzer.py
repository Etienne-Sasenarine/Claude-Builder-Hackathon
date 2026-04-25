"""
MindSculpt - Real-time gesture analyzer and hand controls.
"""

from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from bootstrap import ensure_user_site_on_path

ensure_user_site_on_path()

import cv2
import numpy as np

MEDIAPIPE_AVAILABLE = False

try:
    import mediapipe as mp

    MEDIAPIPE_AVAILABLE = True
except Exception as exc:
    mp = None
    print(f"Warning: MediaPipe not available, using OpenCV fallback ({exc})")


class GestureAnalyzer:
    """Analyze hand motion and derive drawing and manipulation gestures."""

    WINDOW_SIZE = 10
    DETECTOR_MAX_WIDTH = 640
    TASK_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]

    def __init__(self):
        self.backend = "fallback"
        self.last_entries: List[Tuple[np.ndarray, str]] = []

        if MEDIAPIPE_AVAILABLE:
            self._initialize_mediapipe()
        else:
            self.prev_frame = None
            self.frame_count = 0

        self.position_history = deque(maxlen=self.WINDOW_SIZE)
        self.velocity_history = deque(maxlen=self.WINDOW_SIZE)
        self.openness_history = deque(maxlen=self.WINDOW_SIZE)
        self.hand_state_history = deque(maxlen=6)
        self.hand_score_history = deque(maxlen=6)

        self.prev_landmarks = None
        self.prev_timestamp = None
        self.last_pointer_pos = None
        self.stable_hand_state = "tracking"
        self.pointer_history = deque(maxlen=5)

    def _initialize_mediapipe(self):
        self.mp = mp
        self.prev_frame = None
        self.frame_count = 0

        if hasattr(mp, "solutions"):
            self.backend = "legacy"
            self.mp_hands = mp.solutions.hands
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_styles = mp.solutions.drawing_styles
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=0.65,
                min_tracking_confidence=0.55,
            )
            return

        try:
            from mediapipe.tasks.python.core.base_options import BaseOptions
            from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
            from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker
            from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarkerOptions

            if not self.TASK_MODEL_PATH.exists():
                print(f"Warning: MediaPipe task model not found at {self.TASK_MODEL_PATH}, using OpenCV fallback")
                self.backend = "fallback"
                return

            self.backend = "tasks"
            self.mp_image = mp.Image
            self.mp_image_format = mp.ImageFormat
            self.task_running_mode = VisionTaskRunningMode
            options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.TASK_MODEL_PATH)),
                running_mode=VisionTaskRunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.65,
                min_hand_presence_confidence=0.55,
                min_tracking_confidence=0.55,
            )
            self.hand_landmarker = HandLandmarker.create_from_options(options)
        except Exception as exc:
            print(f"Warning: MediaPipe Tasks initialization failed, using OpenCV fallback ({exc})")
            self.backend = "fallback"

    def process_frame(self, frame: np.ndarray, timestamp: float) -> Optional[Dict[str, float]]:
        if len(frame.shape) == 3 and frame.shape[2] == 4:
            frame = frame[:, :, :3]

        detector_frame = self._prepare_detector_frame(frame)

        if self.backend == "legacy":
            frame_rgb = cv2.cvtColor(detector_frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(frame_rgb)
            self.last_entries = self._legacy_entries(results)
            if not self.last_entries:
                self.last_pointer_pos = None
                return None
            return self._extract_features(self.last_entries, frame.shape, timestamp)

        if self.backend == "tasks":
            frame_rgb = cv2.cvtColor(detector_frame, cv2.COLOR_BGR2RGB)
            mp_image = self.mp_image(image_format=self.mp_image_format.SRGB, data=frame_rgb)
            results = self.hand_landmarker.detect_for_video(mp_image, int(timestamp * 1000))
            self.last_entries = self._task_entries(results)
            if not self.last_entries:
                self.last_pointer_pos = None
                return None
            return self._extract_features(self.last_entries, frame.shape, timestamp)

        return self._process_fallback(frame, timestamp)

    def _prepare_detector_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[1] <= self.DETECTOR_MAX_WIDTH:
            return frame
        scale = self.DETECTOR_MAX_WIDTH / frame.shape[1]
        return cv2.resize(
            frame,
            (self.DETECTOR_MAX_WIDTH, max(1, int(frame.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )

    def _legacy_entries(self, results) -> List[Tuple[np.ndarray, str]]:
        entries: List[Tuple[np.ndarray, str]] = []
        landmarks = results.multi_hand_landmarks or []
        handedness = results.multi_handedness or []
        for idx, hand_landmarks in enumerate(landmarks):
            label = "Unknown"
            if idx < len(handedness) and handedness[idx].classification:
                label = handedness[idx].classification[0].label
            entries.append((self._legacy_landmarks_to_array(hand_landmarks), label))
        return entries

    def _task_entries(self, results) -> List[Tuple[np.ndarray, str]]:
        entries: List[Tuple[np.ndarray, str]] = []
        hand_landmarks = getattr(results, "hand_landmarks", []) or []
        handedness = getattr(results, "handedness", []) or []
        for idx, landmarks in enumerate(hand_landmarks):
            label = "Unknown"
            if idx < len(handedness) and handedness[idx]:
                label = handedness[idx][0].category_name or "Unknown"
            entries.append((self._task_landmarks_to_array(landmarks), label))
        return entries

    def draw_debug(self, frame: np.ndarray):
        for landmarks, _label in self.last_entries:
            self._draw_connections(frame, landmarks)
            for point in landmarks:
                x = int(point[0] * frame.shape[1])
                y = int(point[1] * frame.shape[0])
                cv2.circle(frame, (x, y), 3, (120, 255, 160), -1, cv2.LINE_AA)

        if self.last_pointer_pos is not None:
            cv2.circle(frame, self.last_pointer_pos, 10, (80, 220, 255), 2)

    def _draw_connections(self, frame: np.ndarray, landmarks: np.ndarray):
        for start, end in self.HAND_CONNECTIONS:
            p1 = (int(landmarks[start][0] * frame.shape[1]), int(landmarks[start][1] * frame.shape[0]))
            p2 = (int(landmarks[end][0] * frame.shape[1]), int(landmarks[end][1] * frame.shape[0]))
            cv2.line(frame, p1, p2, (90, 180, 255), 2, cv2.LINE_AA)

    def _extract_features(
        self,
        hand_entries: List[Tuple[np.ndarray, str]],
        frame_shape: Tuple[int, int, int],
        timestamp: float,
    ) -> Dict[str, float]:
        primary_label, primary_landmarks = self._get_primary_hand(hand_entries)

        palm_center = self._get_palm_center(primary_landmarks)
        self.position_history.append(palm_center)

        velocity = self._calculate_velocity(palm_center, timestamp)
        openness = self._calculate_openness(primary_landmarks)
        jerkiness = self._calculate_jerkiness()
        symmetry = self._calculate_symmetry(hand_entries)

        finger_states = self._get_finger_states(primary_landmarks, primary_label)
        extended_count = sum(1 for value in finger_states.values() if value)
        hand_metrics = self._get_hand_shape_metrics(primary_landmarks, finger_states)
        is_pinching = self._is_pinching(primary_landmarks, hand_metrics["palm_scale"])
        is_pointing = finger_states["index"] and not (
            finger_states["middle"] or finger_states["ring"] or finger_states["pinky"]
        )
        open_palm_score = self._open_palm_score(hand_metrics, extended_count, is_pinching, is_pointing)
        fist_score = self._fist_score(hand_metrics, extended_count, is_pinching, is_pointing)
        is_open_palm = open_palm_score >= 0.58
        is_fist = fist_score >= 0.62
        is_thumbs_up = self._is_thumbs_up(primary_landmarks, finger_states)

        pointer_pos = None
        pointer_norm = None
        pinch_norm = None

        if is_pointing:
            h, w = frame_shape[:2]
            pointer_norm = self._get_stable_pointer(primary_landmarks)
            pointer_pos = (int(pointer_norm[0] * w), int(pointer_norm[1] * h))
            self.last_pointer_pos = pointer_pos
        else:
            self.last_pointer_pos = None
            self.pointer_history.clear()

        if is_pinching:
            pinch_center = (primary_landmarks[4][:2] + primary_landmarks[8][:2]) / 2.0
            pinch_norm = (float(pinch_center[0]), float(pinch_center[1]))

        self.velocity_history.append(velocity)
        self.openness_history.append(openness)
        self.prev_landmarks = primary_landmarks
        self.prev_timestamp = timestamp

        raw_state, raw_score = self._classify_hand_state(
            is_pointing,
            is_open_palm,
            is_pinching,
            is_fist,
            is_thumbs_up,
            open_palm_score,
            fist_score,
            hand_metrics,
        )
        stable_state = self._smooth_hand_state(raw_state, raw_score)

        return {
            "velocity": float(np.clip(velocity, 0.0, 1.0)),
            "openness": float(np.clip(openness, 0.0, 1.0)),
            "jerkiness": float(np.clip(jerkiness, 0.0, 1.0)),
            "symmetry": float(np.clip(symmetry, 0.0, 1.0)),
            "pointer_pos": pointer_pos,
            "pointer_norm": pointer_norm,
            "pinch_norm": pinch_norm,
            "is_drawing": stable_state == "point",
            "is_open_palm": stable_state == "open_palm",
            "is_pinching": stable_state == "pinch",
            "is_fist": stable_state == "fist",
            "is_thumbs_up": stable_state == "thumbs_up",
            "hand_state": stable_state,
            "raw_hand_state": raw_state,
            "gesture_confidence": float(np.clip(raw_score, 0.0, 1.0)),
            "open_palm_score": float(np.clip(open_palm_score, 0.0, 1.0)),
            "fist_score": float(np.clip(fist_score, 0.0, 1.0)),
            "hand_count": len(hand_entries),
        }

    def _get_primary_hand(self, hand_entries: List[Tuple[np.ndarray, str]]) -> Tuple[str, np.ndarray]:
        for landmarks, label in hand_entries:
            if label == "Right":
                return label, landmarks
        landmarks, label = hand_entries[0]
        return label, landmarks

    def _legacy_landmarks_to_array(self, hand_landmarks) -> np.ndarray:
        return np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32)

    def _task_landmarks_to_array(self, landmarks) -> np.ndarray:
        return np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

    def _get_palm_center(self, landmarks: np.ndarray) -> np.ndarray:
        return np.mean(landmarks[[0, 5, 9, 13, 17]], axis=0)

    def _calculate_velocity(self, current_pos: np.ndarray, timestamp: float) -> float:
        if self.prev_landmarks is None or self.prev_timestamp is None:
            return 0.0
        dt = timestamp - self.prev_timestamp
        if dt <= 0:
            return 0.0
        prev_center = self._get_palm_center(self.prev_landmarks)
        displacement = np.linalg.norm(current_pos[:2] - prev_center[:2])
        velocity = displacement / (dt + 1e-6)
        return min(velocity / 0.45, 1.0)

    def _calculate_openness(self, landmarks: np.ndarray) -> float:
        tips = landmarks[[4, 8, 12, 16, 20]]
        mcps = landmarks[[1, 5, 9, 13, 17]]
        finger_lengths = np.linalg.norm(tips - mcps, axis=1)
        avg_length = float(np.mean(finger_lengths))
        spreads = [np.linalg.norm(tips[i] - tips[i + 1]) for i in range(4)]
        avg_spread = float(np.mean(spreads))
        openness = (avg_length * 0.6 + avg_spread * 0.4) / 0.3
        return min(max(openness, 0.0), 1.0)

    def _calculate_jerkiness(self) -> float:
        if len(self.velocity_history) < 3:
            return 0.0
        velocities = np.array(self.velocity_history, dtype=np.float32)
        accelerations = np.diff(velocities)
        if len(accelerations) < 2:
            return 0.0
        jerks = np.diff(accelerations)
        return min(float(np.mean(np.abs(jerks))) / 0.5, 1.0)

    def _calculate_symmetry(self, hand_entries: List[Tuple[np.ndarray, str]]) -> float:
        if len(hand_entries) < 2:
            return 1.0

        left_landmarks = None
        right_landmarks = None
        for landmarks, label in hand_entries:
            if label == "Left":
                left_landmarks = landmarks
            elif label == "Right":
                right_landmarks = landmarks
        if left_landmarks is None or right_landmarks is None:
            return 1.0

        right_mirrored = right_landmarks.copy()
        right_mirrored[:, 0] = 1.0 - right_mirrored[:, 0]
        avg_distance = np.mean(np.linalg.norm(left_landmarks - right_mirrored, axis=1))
        return 1.0 - min(avg_distance / 0.5, 1.0)

    def _get_finger_states(self, landmarks: np.ndarray, handedness: str) -> Dict[str, bool]:
        palm_scale = self._palm_scale(landmarks)
        thumb_tip = landmarks[4][:2]
        thumb_ip = landmarks[3][:2]
        thumb_mcp = landmarks[2][:2]
        index_mcp = landmarks[5][:2]
        thumb_open = (
            np.linalg.norm(thumb_tip - index_mcp) > palm_scale * 0.42
            and np.linalg.norm(thumb_tip - thumb_mcp) > np.linalg.norm(thumb_ip - thumb_mcp) * 1.05
        )

        def finger_extended(tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
            tip = landmarks[tip_idx][:2]
            pip = landmarks[pip_idx][:2]
            mcp = landmarks[mcp_idx][:2]
            palm = self._get_palm_center(landmarks)[:2]
            return bool(
                tip[1] < pip[1] - palm_scale * 0.08
                and np.linalg.norm(tip - palm) > np.linalg.norm(pip - palm) * 1.08
                and np.linalg.norm(tip - mcp) > palm_scale * 0.55
            )

        return {
            "thumb": bool(thumb_open),
            "index": finger_extended(8, 6, 5),
            "middle": finger_extended(12, 10, 9),
            "ring": finger_extended(16, 14, 13),
            "pinky": finger_extended(20, 18, 17),
        }

    def _is_pinching(self, landmarks: np.ndarray, palm_scale: float) -> bool:
        return np.linalg.norm(landmarks[4][:2] - landmarks[8][:2]) < max(0.035, palm_scale * 0.33)

    def _is_thumbs_up(self, landmarks: np.ndarray, finger_states: Dict[str, bool]) -> bool:
        fingers_folded = not finger_states["index"] and not finger_states["middle"] and not finger_states["ring"] and not finger_states["pinky"]
        thumb_vertical = landmarks[4][1] < landmarks[3][1] < landmarks[2][1]
        return bool(finger_states["thumb"] and fingers_folded and thumb_vertical)

    def _get_stable_pointer(self, landmarks: np.ndarray) -> Tuple[float, float]:
        tip = landmarks[8][:2]
        dip = landmarks[7][:2]
        pip = landmarks[6][:2]
        mcp = landmarks[5][:2]
        wrist = landmarks[0][:2]

        direction = tip - pip
        pointer = tip + direction * 0.18
        pointer = pointer * 0.62 + dip * 0.18 + pip * 0.12 + mcp * 0.05 + wrist * 0.03
        pointer = np.clip(pointer, 0.0, 1.0)
        self.pointer_history.append(pointer)
        smoothed = np.mean(np.stack(self.pointer_history), axis=0)
        return (float(smoothed[0]), float(smoothed[1]))

    def _classify_hand_state(
        self,
        is_pointing: bool,
        is_open_palm: bool,
        is_pinching: bool,
        is_fist: bool,
        is_thumbs_up: bool,
        open_palm_score: float,
        fist_score: float,
        hand_metrics: Dict[str, float],
    ) -> Tuple[str, float]:
        if is_pinching:
            return "pinch", 0.95
        if is_thumbs_up:
            return "thumbs_up", 0.88
        if is_pointing:
            return "point", float(np.clip(hand_metrics["index_lead"], 0.0, 1.0))
        if is_open_palm:
            return "open_palm", open_palm_score
        if is_fist:
            return "fist", fist_score
        return "tracking", 0.2

    def _smooth_hand_state(self, state: str, score: float) -> str:
        self.hand_state_history.append(state)
        self.hand_score_history.append(score)
        counts: Dict[str, int] = {}
        for item in self.hand_state_history:
            counts[item] = counts.get(item, 0) + 1
        candidate = max(counts.items(), key=lambda pair: pair[1])[0]
        candidate_scores = [
            s for item, s in zip(self.hand_state_history, self.hand_score_history)
            if item == candidate
        ]
        mean_score = float(np.mean(candidate_scores)) if candidate_scores else 0.0
        if counts[candidate] >= 3 and mean_score >= 0.55:
            self.stable_hand_state = candidate
        elif state == self.stable_hand_state and score >= 0.48:
            self.stable_hand_state = state
        elif candidate == "tracking" and counts[candidate] >= 4:
            self.stable_hand_state = "tracking"
        return self.stable_hand_state

    def _palm_scale(self, landmarks: np.ndarray) -> float:
        wrist = landmarks[0][:2]
        middle_mcp = landmarks[9][:2]
        index_mcp = landmarks[5][:2]
        pinky_mcp = landmarks[17][:2]
        return float(
            max(
                0.08,
                0.5 * np.linalg.norm(wrist - middle_mcp) + 0.5 * np.linalg.norm(index_mcp - pinky_mcp),
            )
        )

    def _get_hand_shape_metrics(self, landmarks: np.ndarray, finger_states: Dict[str, bool]) -> Dict[str, float]:
        palm_center = self._get_palm_center(landmarks)[:2]
        palm_scale = self._palm_scale(landmarks)
        tip_indices = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
        mcp_indices = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
        fingertip_distances = []
        curl_values = []
        for name, tip_idx in tip_indices.items():
            tip = landmarks[tip_idx][:2]
            mcp = landmarks[mcp_indices[name]][:2]
            tip_to_palm = np.linalg.norm(tip - palm_center) / palm_scale
            fingertip_distances.append(tip_to_palm)
            curl_values.append(np.linalg.norm(tip - mcp) / palm_scale)
        finger_spread = float(np.mean([
            np.linalg.norm(landmarks[8][:2] - landmarks[12][:2]),
            np.linalg.norm(landmarks[12][:2] - landmarks[16][:2]),
            np.linalg.norm(landmarks[16][:2] - landmarks[20][:2]),
        ]) / palm_scale)
        index_tip = landmarks[8][:2]
        middle_tip = landmarks[12][:2]
        ring_tip = landmarks[16][:2]
        index_lead = (
            np.linalg.norm(index_tip - palm_center)
            - 0.5 * (np.linalg.norm(middle_tip - palm_center) + np.linalg.norm(ring_tip - palm_center))
        ) / palm_scale
        return {
            "palm_scale": palm_scale,
            "avg_tip_distance": float(np.mean(fingertip_distances)),
            "avg_curl": float(np.mean(curl_values)),
            "finger_spread": float(finger_spread),
            "index_lead": float(np.clip(index_lead / 0.45, 0.0, 1.0)),
            "extended_non_thumb": float(sum(
                1 for name in ("index", "middle", "ring", "pinky") if finger_states[name]
            )),
        }

    def _open_palm_score(
        self,
        hand_metrics: Dict[str, float],
        extended_count: int,
        is_pinching: bool,
        is_pointing: bool,
    ) -> float:
        if is_pinching or is_pointing:
            return 0.0
        score = (
            min(1.0, hand_metrics["avg_tip_distance"] / 1.0) * 0.42
            + min(1.0, hand_metrics["finger_spread"] / 0.42) * 0.24
            + min(1.0, extended_count / 5.0) * 0.34
        )
        return float(np.clip(score, 0.0, 1.0))

    def _fist_score(
        self,
        hand_metrics: Dict[str, float],
        extended_count: int,
        is_pinching: bool,
        is_pointing: bool,
    ) -> float:
        if is_pinching or is_pointing:
            return 0.0
        folded_bonus = 1.0 - min(1.0, extended_count / 4.0)
        compact_bonus = 1.0 - min(1.0, hand_metrics["avg_tip_distance"] / 0.7)
        curl_bonus = 1.0 - min(1.0, hand_metrics["avg_curl"] / 0.9)
        spread_bonus = 1.0 - min(1.0, hand_metrics["finger_spread"] / 0.3)
        score = 0.34 * folded_bonus + 0.28 * compact_bonus + 0.24 * curl_bonus + 0.14 * spread_bonus
        return float(np.clip(score, 0.0, 1.0))

    def _process_fallback(self, frame: np.ndarray, timestamp: float) -> Optional[Dict[str, float]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.prev_frame is None:
            self.prev_frame = gray
            return None

        frame_delta = cv2.absdiff(self.prev_frame, gray)
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        self.prev_frame = gray
        self.frame_count += 1

        if not contours:
            return None

        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        if area < 1000:
            return None

        x, y, w, h = cv2.boundingRect(largest_contour)
        center = np.array([x + w / 2, y + h / 2, 0.0], dtype=np.float32)
        self.position_history.append(center)

        velocity = self._calculate_velocity(center, timestamp)
        openness = min(w / (h + 1e-6), 1.0)
        jerkiness = self._calculate_jerkiness()
        symmetry = 1.0 - abs(center[0] - frame.shape[1] / 2) / (frame.shape[1] / 2)

        pointer = (int(center[0]), int(center[1]))
        self.last_pointer_pos = pointer

        return {
            "velocity": float(np.clip(velocity, 0.0, 1.0)),
            "openness": float(np.clip(openness, 0.0, 1.0)),
            "jerkiness": float(np.clip(jerkiness, 0.0, 1.0)),
            "symmetry": float(np.clip(symmetry, 0.0, 1.0)),
            "pointer_pos": pointer,
            "pointer_norm": (
                float(center[0] / max(1, frame.shape[1])),
                float(center[1] / max(1, frame.shape[0])),
            ),
            "pinch_norm": None,
            "is_drawing": True,
            "is_open_palm": False,
            "is_pinching": False,
            "is_fist": False,
            "is_thumbs_up": False,
            "hand_state": "point",
            "hand_count": 1,
        }

    def get_smoothed_features(self) -> Dict[str, float]:
        if not self.velocity_history or not self.openness_history:
            return {"velocity": 0.0, "openness": 0.5, "jerkiness": 0.0, "symmetry": 1.0}
        return {
            "velocity": float(np.mean(list(self.velocity_history))),
            "openness": float(np.mean(list(self.openness_history))),
            "jerkiness": float(self._calculate_jerkiness()),
            "symmetry": 1.0,
        }

    def reset(self):
        self.position_history.clear()
        self.velocity_history.clear()
        self.openness_history.clear()
        self.hand_state_history.clear()
        self.pointer_history.clear()
        self.prev_landmarks = None
        self.prev_timestamp = None
        self.last_pointer_pos = None
        self.stable_hand_state = "tracking"
