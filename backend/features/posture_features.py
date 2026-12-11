"""
Reusable Posture Feature Engineering Module (Phase 2).

Computes scale-normalized geometric posture measurements and temporal motion features
from MediaPipe's 33 normalized body landmarks.

Disclaimer:
    These geometric measurements are heuristic computer-vision approximations intended
    solely for ergonomic awareness and educational demonstration—not medical diagnosis.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from backend.camera.pose_landmarker import BodyLandmark, PoseDetectionResult

# MediaPipe Pose landmark indices used in ergonomic calculations
IDX_NOSE = 0
IDX_LEFT_EYE = 2
IDX_RIGHT_EYE = 5
IDX_LEFT_EAR = 7
IDX_RIGHT_EAR = 8
IDX_LEFT_SHOULDER = 11
IDX_RIGHT_SHOULDER = 12
IDX_LEFT_ELBOW = 13
IDX_RIGHT_ELBOW = 14
IDX_LEFT_WRIST = 15
IDX_RIGHT_WRIST = 16
IDX_LEFT_HIP = 23
IDX_RIGHT_HIP = 24
IDX_LEFT_KNEE = 25
IDX_RIGHT_KNEE = 26

EPSILON = 1e-6

# Ordered, human-readable feature names used across tabular ML (ANN, KNN) and XAI (SHAP, LIME)
POSTURE_FEATURE_NAMES: tuple[str, ...] = (
    "head_x_offset_norm",
    "head_y_offset_norm",
    "head_z_forward_norm",
    "neck_inclination_deg",
    "neck_lateral_tilt_deg",
    "shoulder_alignment_diff",
    "shoulder_roll_deg",
    "left_shoulder_angle_deg",
    "right_shoulder_angle_deg",
    "left_elbow_angle_deg",
    "right_elbow_angle_deg",
    "torso_inclination_deg",
    "torso_forward_lean_z",
    "hip_alignment_diff",
    "hip_roll_deg",
    "body_symmetry_score",
    "head_to_shoulder_v_dist",
    "head_to_shoulder_h_dist",
    "torso_height_norm",
    "shoulder_width_norm",
    "wrist_velocity",
    "upper_body_velocity",
    "neck_inclination_delta",
    "torso_inclination_delta",
    "posture_variability_std",
    "hip_knee_vertical_ratio",
)


@dataclass(frozen=True)
class PostureMeasurements:
    """Named posture and movement metrics for a single frame."""

    head_x_offset_norm: float
    head_y_offset_norm: float
    head_z_forward_norm: float
    neck_inclination_deg: float
    neck_lateral_tilt_deg: float
    shoulder_alignment_diff: float
    shoulder_roll_deg: float
    left_shoulder_angle_deg: float
    right_shoulder_angle_deg: float
    left_elbow_angle_deg: float
    right_elbow_angle_deg: float
    torso_inclination_deg: float
    torso_forward_lean_z: float
    hip_alignment_diff: float
    hip_roll_deg: float
    body_symmetry_score: float
    head_to_shoulder_v_dist: float
    head_to_shoulder_h_dist: float
    torso_height_norm: float
    shoulder_width_norm: float
    wrist_velocity: float
    upper_body_velocity: float
    neck_inclination_delta: float
    torso_inclination_delta: float
    posture_variability_std: float
    hip_knee_vertical_ratio: float

    def to_dict(self) -> dict[str, float]:
        """Return dictionary keyed by POSTURE_FEATURE_NAMES."""
        return {name: round(float(getattr(self, name)), 5) for name in POSTURE_FEATURE_NAMES}

    def to_vector(self) -> np.ndarray:
        """Return ordered float32 numpy array matching POSTURE_FEATURE_NAMES."""
        return np.array(
            [float(getattr(self, name)) for name in POSTURE_FEATURE_NAMES],
            dtype=np.float32,
        )


def _angle_between_3_points(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float:
    """Compute interior angle ABC in degrees [0, 180]."""
    ba = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float64)
    bc = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float64)
    norm_prod = (np.linalg.norm(ba) * np.linalg.norm(bc)) + EPSILON
    cosine = float(np.clip(np.dot(ba, bc) / norm_prod, -1.0, 1.0))
    return float(math.degrees(math.acos(cosine)))


def _angle_from_vertical(
    dx: float,
    dy: float,
) -> float:
    """
    Compute deviation angle (degrees) from the upward vertical vector (0, -1)
    in image coordinates where +y points downward.
    """
    magnitude = math.hypot(dx, dy) + EPSILON
    # Dot product with (0, -1) is -dy
    cosine = max(-1.0, min(1.0, -dy / magnitude))
    return float(math.degrees(math.acos(cosine)))


def _line_roll_degrees(
    left_pt: tuple[float, float],
    right_pt: tuple[float, float],
) -> float:
    """Compute signed tilt angle (degrees) relative to horizontal axis."""
    dx = right_pt[0] - left_pt[0]
    dy = right_pt[1] - left_pt[1]
    if abs(dx) < EPSILON and abs(dy) < EPSILON:
        return 0.0
    # Use abs(dx) in denominator so camera mirror doesn't flip 180 degrees
    return float(math.degrees(math.atan2(dy, max(abs(dx), EPSILON))))


def _dist_2d(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return float(math.hypot(p1[0] - p2[0], p1[1] - p2[1]))


class PostureFeatureExtractor:
    """
    Stateful, reusable feature extractor transforming 33 MediaPipe Pose landmarks
    into 26 normalized static + temporal ergonomic features.

    Maintains a short sliding history buffer to compute movement velocity and
    posture changes over time. Call `reset()` when switching video clips/subjects.
    """

    def __init__(self, history_window: int = 15) -> None:
        self.history_window = max(2, history_window)
        self._prev_timestamp_s: float | None = None
        self._prev_wrists: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._prev_upper_body: np.ndarray | None = None
        self._prev_neck_deg: float | None = None
        self._prev_torso_deg: float | None = None
        self._neck_history: deque[float] = deque(maxlen=self.history_window)
        self._torso_history: deque[float] = deque(maxlen=self.history_window)

    def reset(self) -> None:
        """Clear temporal state between independent recordings or subjects."""
        self._prev_timestamp_s = None
        self._prev_wrists = None
        self._prev_upper_body = None
        self._prev_neck_deg = None
        self._prev_torso_deg = None
        self._neck_history.clear()
        self._torso_history.clear()

    def extract(
        self,
        landmarks: Sequence[BodyLandmark] | np.ndarray,
        timestamp_s: float | None = None,
    ) -> PostureMeasurements:
        """
        Compute all 26 ergonomic and motion features from 33 landmarks.

        Args:
            landmarks: Either a sequence of 33 BodyLandmark objects or a (33, 4) / (132,)
                       numpy array [x, y, z, visibility].
            timestamp_s: Timestamp in seconds for velocity normalization. If None, uses
                         a fixed 1/30 s step per frame.
        """
        pts = self._normalize_input(landmarks)

        nose = (float(pts[IDX_NOSE, 0]), float(pts[IDX_NOSE, 1]))
        l_ear = (float(pts[IDX_LEFT_EAR, 0]), float(pts[IDX_LEFT_EAR, 1]))
        r_ear = (float(pts[IDX_RIGHT_EAR, 0]), float(pts[IDX_RIGHT_EAR, 1]))
        l_sh = (float(pts[IDX_LEFT_SHOULDER, 0]), float(pts[IDX_LEFT_SHOULDER, 1]))
        r_sh = (float(pts[IDX_RIGHT_SHOULDER, 0]), float(pts[IDX_RIGHT_SHOULDER, 1]))
        l_el = (float(pts[IDX_LEFT_ELBOW, 0]), float(pts[IDX_LEFT_ELBOW, 1]))
        r_el = (float(pts[IDX_RIGHT_ELBOW, 0]), float(pts[IDX_RIGHT_ELBOW, 1]))
        l_wr = (float(pts[IDX_LEFT_WRIST, 0]), float(pts[IDX_LEFT_WRIST, 1]))
        r_wr = (float(pts[IDX_RIGHT_WRIST, 0]), float(pts[IDX_RIGHT_WRIST, 1]))
        l_hip = (float(pts[IDX_LEFT_HIP, 0]), float(pts[IDX_LEFT_HIP, 1]))
        r_hip = (float(pts[IDX_RIGHT_HIP, 0]), float(pts[IDX_RIGHT_HIP, 1]))
        l_knee = (float(pts[IDX_LEFT_KNEE, 0]), float(pts[IDX_LEFT_KNEE, 1]))
        r_knee = (float(pts[IDX_RIGHT_KNEE, 0]), float(pts[IDX_RIGHT_KNEE, 1]))

        ear_mid = ((l_ear[0] + r_ear[0]) * 0.5, (l_ear[1] + r_ear[1]) * 0.5)
        sh_mid = ((l_sh[0] + r_sh[0]) * 0.5, (l_sh[1] + r_sh[1]) * 0.5)
        hip_mid = ((l_hip[0] + r_hip[0]) * 0.5, (l_hip[1] + r_hip[1]) * 0.5)
        knee_mid = ((l_knee[0] + r_knee[0]) * 0.5, (l_knee[1] + r_knee[1]) * 0.5)

        # Scale references for camera-distance invariance
        shoulder_width = max(_dist_2d(l_sh, r_sh), 0.05)
        torso_height = max(_dist_2d(sh_mid, hip_mid), 0.05)
        hip_width = max(_dist_2d(l_hip, r_hip), 0.05)

        # 1. Head position relative to shoulder midpoint (normalized by shoulder width)
        head_x_offset_norm = (nose[0] - sh_mid[0]) / shoulder_width
        head_y_offset_norm = (sh_mid[1] - nose[1]) / torso_height  # positive when head is above shoulders
        nose_z = float(pts[IDX_NOSE, 2])
        sh_mid_z = float((pts[IDX_LEFT_SHOULDER, 2] + pts[IDX_RIGHT_SHOULDER, 2]) * 0.5)
        # Positive value means head/nose is closer to camera (forward head posture)
        head_z_forward_norm = (sh_mid_z - nose_z) / shoulder_width

        # 2. Neck inclination & lateral tilt
        # Neck inclination uses ear-midpoint to shoulder-midpoint vs vertical + forward z projection
        neck_dx_2d = ear_mid[0] - sh_mid[0]
        neck_dy_2d = ear_mid[1] - sh_mid[1]
        ear_mid_z = float((pts[IDX_LEFT_EAR, 2] + pts[IDX_RIGHT_EAR, 2]) * 0.5)
        neck_dz = ear_mid_z - sh_mid_z
        # Combine lateral + sagittal projection relative to vertical axis
        neck_radial = math.hypot(neck_dx_2d, neck_dz)
        neck_inclination_deg = _angle_from_vertical(neck_radial, neck_dy_2d)
        neck_lateral_tilt_deg = _line_roll_degrees(l_ear, r_ear)

        # 3. Shoulder alignment & roll
        shoulder_alignment_diff = abs(l_sh[1] - r_sh[1]) / shoulder_width
        shoulder_roll_deg = _line_roll_degrees(l_sh, r_sh)

        # 4. Shoulder & elbow angles (key for arm movement and posture)
        left_shoulder_angle_deg = _angle_between_3_points(l_hip, l_sh, l_el)
        right_shoulder_angle_deg = _angle_between_3_points(r_hip, r_sh, r_el)
        left_elbow_angle_deg = _angle_between_3_points(l_sh, l_el, l_wr)
        right_elbow_angle_deg = _angle_between_3_points(r_sh, r_el, r_wr)

        # 5. Torso inclination (2D vertical deviation + sagittal z lean)
        torso_dx = sh_mid[0] - hip_mid[0]
        torso_dy = sh_mid[1] - hip_mid[1]
        hip_mid_z = float((pts[IDX_LEFT_HIP, 2] + pts[IDX_RIGHT_HIP, 2]) * 0.5)
        torso_dz = sh_mid_z - hip_mid_z
        torso_inclination_deg = _angle_from_vertical(math.hypot(torso_dx, torso_dz), torso_dy)
        # Positive when shoulders are closer to camera than hips (leaning forward toward screen)
        torso_forward_lean_z = (hip_mid_z - sh_mid_z) / torso_height

        # 6. Hip alignment & roll
        hip_alignment_diff = abs(l_hip[1] - r_hip[1]) / hip_width
        hip_roll_deg = _line_roll_degrees(l_hip, r_hip)

        # 7. Body symmetry score in [0, 1] (1 = perfectly symmetric left vs right)
        l_arm_dist = _dist_2d(l_sh, l_wr) / torso_height
        r_arm_dist = _dist_2d(r_sh, r_wr) / torso_height
        sh_mid_x = sh_mid[0]
        l_sh_span = abs(l_sh[0] - sh_mid_x) / shoulder_width
        r_sh_span = abs(r_sh[0] - sh_mid_x) / shoulder_width
        asymmetry = (
            shoulder_alignment_diff
            + hip_alignment_diff
            + abs(l_arm_dist - r_arm_dist)
            + abs(l_sh_span - r_sh_span)
        ) / 4.0
        body_symmetry_score = float(max(0.0, min(1.0, 1.0 - asymmetry)))

        # 8. Head-to-shoulder displacement (vertical & horizontal normalized distances)
        head_to_shoulder_v_dist = (sh_mid[1] - ear_mid[1]) / torso_height
        head_to_shoulder_h_dist = abs(nose[0] - sh_mid[0]) / shoulder_width

        # 9. Sitting vs Standing cue: vertical hip-to-knee drop normalized by torso height
        hip_knee_vertical_ratio = (knee_mid[1] - hip_mid[1]) / torso_height

        # 10. Movement velocity & posture change over time
        dt = self._compute_dt(timestamp_s)
        current_wrists = (l_wr, r_wr)
        current_upper_body = np.array(
            [
                nose[0], nose[1],
                l_sh[0], l_sh[1],
                r_sh[0], r_sh[1],
                l_el[0], l_el[1],
                r_el[0], r_el[1],
                l_wr[0], l_wr[1],
                r_wr[0], r_wr[1],
            ],
            dtype=np.float32,
        )

        if self._prev_wrists is not None and self._prev_upper_body is not None:
            l_w_move = _dist_2d(l_wr, self._prev_wrists[0]) / shoulder_width
            r_w_move = _dist_2d(r_wr, self._prev_wrists[1]) / shoulder_width
            wrist_velocity = ((l_w_move + r_w_move) * 0.5) / dt

            upper_diff = np.linalg.norm(current_upper_body - self._prev_upper_body) / shoulder_width
            upper_body_velocity = float(upper_diff / dt)
        else:
            wrist_velocity = 0.0
            upper_body_velocity = 0.0

        if self._prev_neck_deg is not None and self._prev_torso_deg is not None:
            neck_inclination_delta = abs(neck_inclination_deg - self._prev_neck_deg)
            torso_inclination_delta = abs(torso_inclination_deg - self._prev_torso_deg)
        else:
            neck_inclination_delta = 0.0
            torso_inclination_delta = 0.0

        self._neck_history.append(neck_inclination_deg)
        self._torso_history.append(torso_inclination_deg)
        posture_variability_std = float(
            0.5 * (np.std(self._neck_history) + np.std(self._torso_history))
        )

        # Update temporal state
        self._prev_wrists = current_wrists
        self._prev_upper_body = current_upper_body
        self._prev_neck_deg = neck_inclination_deg
        self._prev_torso_deg = torso_inclination_deg

        return PostureMeasurements(
            head_x_offset_norm=float(head_x_offset_norm),
            head_y_offset_norm=float(head_y_offset_norm),
            head_z_forward_norm=float(head_z_forward_norm),
            neck_inclination_deg=float(neck_inclination_deg),
            neck_lateral_tilt_deg=float(neck_lateral_tilt_deg),
            shoulder_alignment_diff=float(shoulder_alignment_diff),
            shoulder_roll_deg=float(shoulder_roll_deg),
            left_shoulder_angle_deg=float(left_shoulder_angle_deg),
            right_shoulder_angle_deg=float(right_shoulder_angle_deg),
            left_elbow_angle_deg=float(left_elbow_angle_deg),
            right_elbow_angle_deg=float(right_elbow_angle_deg),
            torso_inclination_deg=float(torso_inclination_deg),
            torso_forward_lean_z=float(torso_forward_lean_z),
            hip_alignment_diff=float(hip_alignment_diff),
            hip_roll_deg=float(hip_roll_deg),
            body_symmetry_score=float(body_symmetry_score),
            head_to_shoulder_v_dist=float(head_to_shoulder_v_dist),
            head_to_shoulder_h_dist=float(head_to_shoulder_h_dist),
            torso_height_norm=float(torso_height),
            shoulder_width_norm=float(shoulder_width),
            wrist_velocity=float(wrist_velocity),
            upper_body_velocity=float(upper_body_velocity),
            neck_inclination_delta=float(neck_inclination_delta),
            torso_inclination_delta=float(torso_inclination_delta),
            posture_variability_std=float(posture_variability_std),
            hip_knee_vertical_ratio=float(hip_knee_vertical_ratio),
        )

    def extract_from_pose_result(self, pose_result: PoseDetectionResult) -> PostureMeasurements | None:
        """Convenience wrapper returning None if no body was detected."""
        if not pose_result.detected or len(pose_result.landmarks) != 33:
            return None
        return self.extract(
            landmarks=pose_result.landmarks,
            timestamp_s=pose_result.timestamp_ms / 1000.0,
        )

    def _compute_dt(self, timestamp_s: float | None) -> float:
        default_dt = 1.0 / 30.0
        if timestamp_s is None:
            return default_dt
        if self._prev_timestamp_s is None:
            self._prev_timestamp_s = timestamp_s
            return default_dt
        dt = timestamp_s - self._prev_timestamp_s
        self._prev_timestamp_s = timestamp_s
        return float(max(1e-3, min(1.0, dt))) if dt > 0 else default_dt

    @staticmethod
    def _normalize_input(landmarks: Sequence[BodyLandmark] | np.ndarray) -> np.ndarray:
        if isinstance(landmarks, np.ndarray):
            arr = landmarks.astype(np.float32)
            if arr.shape == (132,):
                return arr.reshape(33, 4)
            if arr.shape == (33, 4) or arr.shape == (33, 3):
                return arr
            raise ValueError(f"Expected landmark array shape (33, 4), (33, 3), or (132,), got {arr.shape}")

        if len(landmarks) != 33:
            raise ValueError(f"Expected 33 BodyLandmark items, got {len(landmarks)}")

        arr = np.empty((33, 4), dtype=np.float32)
        for lm in landmarks:
            arr[lm.index, 0] = lm.x
            arr[lm.index, 1] = lm.y
            arr[lm.index, 2] = lm.z
            arr[lm.index, 3] = lm.visibility
        return arr
