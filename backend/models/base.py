"""
Shared dataset loading, landmark normalization, and Keras training utilities (Phases 4 & 5).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf

from backend.datasets.dataset_schema import (
    DatasetNotReadyError,
    LANDMARK_COLUMNS,
    get_static_split_paths,
    get_temporal_split_path,
)
from backend.features.posture_features import POSTURE_FEATURE_NAMES
from backend.utils.config import ACTIVITY_CLASSES, DATASET_SPLITS_DIR


class ModelNotTrainedError(FileNotFoundError):
    """Raised when inference or XAI is requested for an untrained model."""


def set_deterministic_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_static_feature_splits(
    splits_dir: Path = DATASET_SPLITS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load `static_{train,val,test}.csv` or raise DatasetNotReadyError if missing."""
    paths = get_static_split_paths(splits_dir)
    for split_name, path in paths.items():
        if not path.exists():
            raise DatasetNotReadyError(
                f"Static '{split_name}' split missing at {path}. "
                "Collect or import data and run `python -m backend.datasets.preprocessor` first."
            )

    df_train = pd.read_csv(paths["train"])
    df_val = pd.read_csv(paths["val"])
    df_test = pd.read_csv(paths["test"])
    if df_train.empty or df_test.empty:
        raise DatasetNotReadyError("Static train or test split CSV is empty.")
    return df_train, df_val, df_test


def encode_labels(labels: pd.Series) -> np.ndarray:
    label_to_idx = {c: i for i, c in enumerate(ACTIVITY_CLASSES)}
    encoded = []
    for lbl in labels.astype(str):
        if lbl not in label_to_idx:
            raise ValueError(f"Unknown label '{lbl}' encountered in dataset split.")
        encoded.append(label_to_idx[lbl])
    return np.array(encoded, dtype=np.int64)


def extract_posture_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract the 26 engineered posture features as float32 numpy array."""
    missing = [c for c in POSTURE_FEATURE_NAMES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing posture feature columns in DataFrame: {missing}")
    return df[list(POSTURE_FEATURE_NAMES)].fillna(0.0).to_numpy(dtype=np.float32)


def normalize_landmark_matrix(raw_landmarks: np.ndarray) -> np.ndarray:
    """
    Center 33-point landmarks at the hip midpoint (23, 24) and scale by shoulder width (11, 12)
    for translation- and camera-distance-invariant KNN classification.

    Input shape: (N, 132) -> (33 * [x, y, z, vis])
    Output shape: (N, 132)
    """
    arr = raw_landmarks.astype(np.float32).reshape(-1, 33, 4).copy()
    hip_mid = 0.5 * (arr[:, 23, :3] + arr[:, 24, :3])
    sh_diff = arr[:, 11, :2] - arr[:, 12, :2]
    sh_width = np.maximum(np.linalg.norm(sh_diff, axis=1, keepdims=True), 0.05)

    arr[:, :, :3] = arr[:, :, :3] - hip_mid[:, None, :]
    arr[:, :, :3] = arr[:, :, :3] / sh_width[:, None, :]
    return arr.reshape(-1, 132)


def extract_landmark_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract normalized 132-dim landmark vectors from a split DataFrame."""
    missing = [c for c in LANDMARK_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing landmark columns in DataFrame (first 5): {missing[:5]}")
    raw = df[list(LANDMARK_COLUMNS)].fillna(0.0).to_numpy(dtype=np.float32)
    return normalize_landmark_matrix(raw)


def load_temporal_sequence_splits(
    splits_dir: Path = DATASET_SPLITS_DIR,
) -> dict[str, Any]:
    """Load `(N, T, F)` train/val/test sequence splits from `temporal_splits.npz`."""
    npz_path = get_temporal_split_path(splits_dir)
    if not npz_path.exists():
        raise DatasetNotReadyError(
            f"Temporal sequence splits missing at {npz_path}. "
            "Run `python -m backend.datasets.preprocessor` first."
        )
    data = np.load(npz_path, allow_pickle=True)
    if len(data["X_train"]) == 0 or len(data["X_test"]) == 0:
        raise DatasetNotReadyError(
            "Temporal sequence train or test set is empty. Record longer clips (>= 30 frames) per class."
        )
    return {
        "X_train": data["X_train"].astype(np.float32),
        "y_train": data["y_train"].astype(np.int64),
        "X_val": data["X_val"].astype(np.float32),
        "y_val": data["y_val"].astype(np.int64),
        "X_test": data["X_test"].astype(np.float32),
        "y_test": data["y_test"].astype(np.int64),
    }


def build_standard_keras_callbacks(monitor: str = "val_loss") -> list[tf.keras.callbacks.Callback]:
    """Return lightweight callbacks suitable for CPU training on 16 GB RAM."""
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=8,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            factor=0.5,
            patience=4,
            min_lr=1e-5,
        ),
    ]
