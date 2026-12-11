"""Unit tests for Phase 2: Posture Feature Engineering."""

from __future__ import annotations

import numpy as np

from backend.features.posture_features import (
    IDX_LEFT_EAR,
    IDX_LEFT_ELBOW,
    IDX_LEFT_HIP,
    IDX_LEFT_KNEE,
    IDX_LEFT_SHOULDER,
    IDX_LEFT_WRIST,
    IDX_NOSE,
    IDX_RIGHT_EAR,
    IDX_RIGHT_ELBOW,
    IDX_RIGHT_HIP,
    IDX_RIGHT_KNEE,
    IDX_RIGHT_SHOULDER,
    IDX_RIGHT_WRIST,
    POSTURE_FEATURE_NAMES,
    PostureFeatureExtractor,
)


def _make_upright_pose() -> np.ndarray:
    pts = np.zeros((33, 4), dtype=np.float32)
    pts[:, 3] = 0.95
    pts[IDX_NOSE, :3] = [0.50, 0.20, -0.10]
    pts[IDX_LEFT_EAR, :3] = [0.46, 0.20, -0.05]
    pts[IDX_RIGHT_EAR, :3] = [0.54, 0.20, -0.05]
    pts[IDX_LEFT_SHOULDER, :3] = [0.40, 0.35, -0.05]
    pts[IDX_RIGHT_SHOULDER, :3] = [0.60, 0.35, -0.05]
    pts[IDX_LEFT_ELBOW, :3] = [0.38, 0.50, -0.05]
    pts[IDX_RIGHT_ELBOW, :3] = [0.62, 0.50, -0.05]
    pts[IDX_LEFT_WRIST, :3] = [0.38, 0.62, -0.08]
    pts[IDX_RIGHT_WRIST, :3] = [0.62, 0.62, -0.08]
    pts[IDX_LEFT_HIP, :3] = [0.43, 0.65, -0.05]
    pts[IDX_RIGHT_HIP, :3] = [0.57, 0.65, -0.05]
    pts[IDX_LEFT_KNEE, :3] = [0.43, 0.80, -0.12]
    pts[IDX_RIGHT_KNEE, :3] = [0.57, 0.80, -0.12]
    return pts


def test_feature_vector_dimensions_and_upright_values() -> None:
    extractor = PostureFeatureExtractor()
    upright = _make_upright_pose()
    m = extractor.extract(upright, timestamp_s=0.0)
    vec = m.to_vector()
    assert vec.shape == (len(POSTURE_FEATURE_NAMES),)
    assert np.all(np.isfinite(vec))
    assert m.neck_inclination_deg < 5.0
    assert m.torso_inclination_deg < 5.0
    assert m.shoulder_alignment_diff < 0.01
    assert m.body_symmetry_score > 0.95


def test_forward_leaning_and_neck_bending_increase_angles() -> None:
    extractor = PostureFeatureExtractor()
    leaning = _make_upright_pose()
    # Move head down and forward, and lean shoulders forward
    leaning[IDX_NOSE, :3] = [0.50, 0.32, -0.35]
    leaning[IDX_LEFT_EAR, :3] = [0.46, 0.31, -0.30]
    leaning[IDX_RIGHT_EAR, :3] = [0.54, 0.31, -0.30]
    leaning[IDX_LEFT_SHOULDER, 2] = -0.20
    leaning[IDX_RIGHT_SHOULDER, 2] = -0.20

    m = extractor.extract(leaning, timestamp_s=0.1)
    assert m.neck_inclination_deg > 20.0
    assert m.torso_inclination_deg > 15.0
    assert m.torso_forward_lean_z > 0.3


def test_movement_velocity_detects_arm_motion() -> None:
    extractor = PostureFeatureExtractor()
    f1 = _make_upright_pose()
    f2 = _make_upright_pose()
    f2[IDX_RIGHT_ELBOW, :2] = [0.74, 0.35]
    f2[IDX_RIGHT_WRIST, :2] = [0.85, 0.28]  # rapid arm raise

    m1 = extractor.extract(f1, timestamp_s=1.00)
    m2 = extractor.extract(f2, timestamp_s=1.05)
    assert m1.wrist_velocity == 0.0
    assert m2.wrist_velocity > 5.0
    assert m2.right_shoulder_angle_deg > 60.0
