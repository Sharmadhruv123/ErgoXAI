"""
Centralized configuration and constants for the Explainable AI Ergonomic Risk Analysis System.
Loads environment variables from .env (if present) and defines project-wide paths and labels.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Resolve project root: d:\AI_ML (parent of backend/)
BACKEND_DIR: Path = Path(__file__).resolve().parent.parent
PROJECT_ROOT: Path = BACKEND_DIR.parent

# Load .env from project root without overriding existing process environment variables
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

# Core workspace directories
DATASET_DIR: Path = PROJECT_ROOT / "dataset"
DATASET_RAW_DIR: Path = DATASET_DIR / "raw"
DATASET_PROCESSED_DIR: Path = DATASET_DIR / "processed"
DATASET_CUSTOM_DIR: Path = DATASET_DIR / "custom"
DATASET_SPLITS_DIR: Path = DATASET_DIR / "splits"

TRAINED_MODELS_DIR: Path = PROJECT_ROOT / "trained_models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
DOCUMENTATION_DIR: Path = PROJECT_ROOT / "documentation"
POSE_MODEL_CACHE_DIR: Path = TRAINED_MODELS_DIR / "mediapipe"

# Canonical 6 ergonomic/activity classes
ACTIVITY_CLASSES: tuple[str, ...] = (
    "correct_sitting",
    "slouching",
    "forward_leaning",
    "neck_bending",
    "standing",
    "arm_movement",
)

CLASS_DISPLAY_NAMES: dict[str, str] = {
    "correct_sitting": "Correct Sitting",
    "slouching": "Slouching",
    "forward_leaning": "Forward Leaning",
    "neck_bending": "Neck Bending",
    "standing": "Standing",
    "arm_movement": "Arm Movement",
}

# Ergonomic risk categorization (educational awareness only, not medical diagnosis)
RISKY_POSTURES: frozenset[str] = frozenset(
    {
        "slouching",
        "forward_leaning",
        "neck_bending",
    }
)

POSTURE_RISK_LEVELS: dict[str, str] = {
    "correct_sitting": "low",
    "standing": "low",
    "arm_movement": "low",
    "slouching": "high",
    "forward_leaning": "high",
    "neck_bending": "high",
}

# MediaPipe 33 Pose Landmark names in exact index order (0..32)
MEDIAPIPE_LANDMARK_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)


@dataclass(frozen=True)
class CameraConfig:
    """Configuration for OpenCV webcam capture and MediaPipe Pose Landmarker."""

    camera_index: int = int(os.getenv("CAMERA_INDEX", "0"))
    width: int = int(os.getenv("CAMERA_WIDTH", "640"))
    height: int = int(os.getenv("CAMERA_HEIGHT", "480"))
    fps: int = int(os.getenv("CAMERA_FPS", "30"))
    pose_model_variant: str = os.getenv("POSE_MODEL_VARIANT", "lite").lower()
    min_detection_confidence: float = float(os.getenv("MIN_DETECTION_CONFIDENCE", "0.5"))
    min_presence_confidence: float = float(os.getenv("MIN_PRESENCE_CONFIDENCE", "0.5"))
    min_tracking_confidence: float = float(os.getenv("MIN_TRACKING_CONFIDENCE", "0.5"))


@dataclass(frozen=True)
class AlertConfig:
    """Configuration for the sustained posture alert engine."""

    sustained_seconds: float = float(os.getenv("ALERT_SUSTAINED_SECONDS", "5.0"))
    cooldown_seconds: float = float(os.getenv("ALERT_COOLDOWN_SECONDS", "15.0"))
    confidence_threshold: float = float(os.getenv("ALERT_CONFIDENCE_THRESHOLD", "0.65"))


def ensure_project_directories() -> None:
    """Ensure all required runtime directories exist."""
    for directory in (
        DATASET_RAW_DIR,
        DATASET_PROCESSED_DIR,
        DATASET_CUSTOM_DIR,
        DATASET_SPLITS_DIR,
        TRAINED_MODELS_DIR,
        POSE_MODEL_CACHE_DIR,
        OUTPUTS_DIR,
        DOCUMENTATION_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
