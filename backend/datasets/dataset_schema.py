"""
Dataset schemas, paths, and exceptions for Phase 3 Dataset Management.
"""

from __future__ import annotations

from pathlib import Path

from backend.features.posture_features import POSTURE_FEATURE_NAMES
from backend.utils.config import (
    ACTIVITY_CLASSES,
    DATASET_CUSTOM_DIR,
    DATASET_PROCESSED_DIR,
    DATASET_SPLITS_DIR,
    MEDIAPIPE_LANDMARK_NAMES,
)

# Canonical CSV columns for static frame-level posture records
LANDMARK_COLUMNS: tuple[str, ...] = tuple(
    f"{name}_{axis}"
    for name in MEDIAPIPE_LANDMARK_NAMES
    for axis in ("x", "y", "z", "vis")
)

METADATA_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "recording_id",
    "subject_id",
    "source",
    "label",
    "frame_index",
    "timestamp_s",
    "image_path",
)

STATIC_CSV_COLUMNS: tuple[str, ...] = (
    METADATA_COLUMNS + POSTURE_FEATURE_NAMES + LANDMARK_COLUMNS
)

CNN_IMAGE_SIZE: tuple[int, int] = (128, 128)  # Lightweight for 16 GB RAM CPU training
DEFAULT_SEQUENCE_LENGTH: int = 30
DEFAULT_SEQUENCE_STRIDE: int = 5


class DatasetNotReadyError(FileNotFoundError):
    """Raised when required dataset files or splits are missing or empty."""


def get_static_split_paths(splits_dir: Path = DATASET_SPLITS_DIR) -> dict[str, Path]:
    return {
        "train": splits_dir / "static_train.csv",
        "val": splits_dir / "static_val.csv",
        "test": splits_dir / "static_test.csv",
    }


def get_temporal_split_path(splits_dir: Path = DATASET_SPLITS_DIR) -> Path:
    return splits_dir / "temporal_splits.npz"


def get_master_features_csv(processed_dir: Path = DATASET_PROCESSED_DIR) -> Path:
    return processed_dir / "master_posture_dataset.csv"


def get_custom_manifest_csv(custom_dir: Path = DATASET_CUSTOM_DIR) -> Path:
    return custom_dir / "recordings_manifest.csv"


def validate_activity_label(label: str) -> str:
    normalized = label.strip().lower()
    if normalized not in ACTIVITY_CLASSES:
        raise ValueError(
            f"Invalid activity label '{label}'. Must be one of: {list(ACTIVITY_CLASSES)}"
        )
    return normalized
