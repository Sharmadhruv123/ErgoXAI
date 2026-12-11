"""
Dataset Preprocessor & Subject/Recording-Wise Splitter (Phase 3).

Aggregates CSVs from `dataset/custom/` and `dataset/processed/`, builds:
1. Static posture train/val/test CSV splits (`static_train.csv`, `static_val.csv`, `static_test.csv`)
2. Temporal sequence windows `(N, T, F)` stored in `temporal_splits.npz`
3. Dataset summary statistics for the API and React dashboard

Strictly separates splits by `recording_id` (or `subject_id` when multiple subjects exist)
to prevent temporal/frame data leakage across train, validation, and test sets.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from backend.datasets.dataset_schema import (
    DEFAULT_SEQUENCE_LENGTH,
    DEFAULT_SEQUENCE_STRIDE,
    DatasetNotReadyError,
    STATIC_CSV_COLUMNS,
    get_master_features_csv,
    get_static_split_paths,
    get_temporal_split_path,
)
from backend.features.posture_features import POSTURE_FEATURE_NAMES
from backend.utils.config import (
    ACTIVITY_CLASSES,
    DATASET_CUSTOM_DIR,
    DATASET_PROCESSED_DIR,
    DATASET_SPLITS_DIR,
)
from backend.utils.logger import get_logger

logger = get_logger(__name__)


def collect_all_record_csvs(
    custom_dir: Path = DATASET_CUSTOM_DIR,
    processed_dir: Path = DATASET_PROCESSED_DIR,
) -> pd.DataFrame:
    """Load and concatenate all non-empty custom and processed posture CSVs."""
    csv_files: list[Path] = []
    if custom_dir.exists():
        for p in sorted(custom_dir.rglob("*.csv")):
            if p.name != "recordings_manifest.csv":
                csv_files.append(p)
    if processed_dir.exists():
        master_name = get_master_features_csv(processed_dir).name
        for p in sorted(processed_dir.rglob("*.csv")):
            if p.name != master_name:
                csv_files.append(p)

    frames: list[pd.DataFrame] = []
    for path in csv_files:
        try:
            df = pd.read_csv(path)
            if not df.empty and "label" in df.columns:
                frames.append(df)
        except Exception as exc:
            logger.warning("Skipping unreadable CSV %s: %s", path, exc)

    if not frames:
        raise DatasetNotReadyError(
            "No labeled posture dataset CSVs found in dataset/custom or dataset/processed. "
            "Record custom webcam samples or import COCO/NTU RGB+D data first."
        )

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["label", "recording_id"]).reset_index(drop=True)
    # Ensure consistent column order
    for col in STATIC_CSV_COLUMNS:
        if col not in combined.columns:
            combined[col] = "" if col in ("image_path", "subject_id", "source") else 0.0
    return combined[list(STATIC_CSV_COLUMNS)]


def build_group_splits(
    df: pd.DataFrame,
    group_col: str = "recording_id",
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split DataFrame into train / val / test with zero overlap of `group_col`
    (prevents frame-level leakage from the same recording or subject).
    """
    if df.empty:
        raise DatasetNotReadyError("Cannot split an empty dataset.")

    groups = df[group_col].astype(str)
    unique_groups = groups.nunique()
    if unique_groups < 3:
        raise DatasetNotReadyError(
            f"At least 3 distinct '{group_col}' groups are required for train/val/test splitting "
            f"(found {unique_groups}). Record at least 3 separate clips across your posture classes."
        )

    # First split off test set
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(df, df["label"], groups=groups))
    df_train_val = df.iloc[train_val_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    # Split train_val into train and val
    relative_val = val_size / max(1e-6, (1.0 - test_size))
    if df_train_val[group_col].nunique() < 2:
        raise DatasetNotReadyError(
            f"Insufficient '{group_col}' groups left after test split to create a validation split."
        )

    gss_val = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=random_state)
    train_idx, val_idx = next(
        gss_val.split(df_train_val, df_train_val["label"], groups=df_train_val[group_col].astype(str))
    )
    df_train = df_train_val.iloc[train_idx].reset_index(drop=True)
    df_val = df_train_val.iloc[val_idx].reset_index(drop=True)
    return df_train, df_val, df_test


def build_sequence_windows(
    df: pd.DataFrame,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    stride: int = DEFAULT_SEQUENCE_STRIDE,
    feature_cols: tuple[str, ...] = POSTURE_FEATURE_NAMES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create sliding-window temporal sequences `(N, T, F)` strictly within each `recording_id`
    (never crossing recording boundaries).

    Returns:
        X: float32 array of shape (N, sequence_length, len(feature_cols))
        y: int64 array of shape (N,) matching ACTIVITY_CLASSES indices
        recording_ids: array of shape (N,) with source recording_id per window
    """
    label_to_idx = {label: i for i, label in enumerate(ACTIVITY_CLASSES)}
    sequences: list[np.ndarray] = []
    labels: list[int] = []
    rec_ids: list[str] = []

    for rec_id, group in df.groupby("recording_id", sort=False):
        group_sorted = group.sort_values("frame_index").reset_index(drop=True)
        feat_matrix = group_sorted[list(feature_cols)].to_numpy(dtype=np.float32)
        rec_label_str = str(group_sorted["label"].iloc[0])
        if rec_label_str not in label_to_idx:
            continue
        label_idx = label_to_idx[rec_label_str]

        n_frames = len(feat_matrix)
        if n_frames < sequence_length:
            # Pad short recordings cleanly by repeating the last frame only if at least half-length
            if n_frames >= max(5, sequence_length // 2):
                pad_count = sequence_length - n_frames
                padded = np.vstack([feat_matrix, np.repeat(feat_matrix[-1:], pad_count, axis=0)])
                sequences.append(padded)
                labels.append(label_idx)
                rec_ids.append(str(rec_id))
            continue

        for start in range(0, n_frames - sequence_length + 1, stride):
            window = feat_matrix[start : start + sequence_length]
            sequences.append(window)
            labels.append(label_idx)
            rec_ids.append(str(rec_id))

    if not sequences:
        return (
            np.empty((0, sequence_length, len(feature_cols)), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=object),
        )

    return (
        np.stack(sequences, axis=0).astype(np.float32),
        np.array(labels, dtype=np.int64),
        np.array(rec_ids, dtype=object),
    )


def prepare_all_splits(
    custom_dir: Path = DATASET_CUSTOM_DIR,
    processed_dir: Path = DATASET_PROCESSED_DIR,
    splits_dir: Path = DATASET_SPLITS_DIR,
    group_by: str = "recording_id",
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    stride: int = DEFAULT_SEQUENCE_STRIDE,
) -> dict[str, Any]:
    """
    Full dataset preparation pipeline:
    1. Aggregate custom & processed CSVs into master CSV.
    2. Split into static train/val/test CSVs without recording/subject leakage.
    3. Generate temporal sequences `(N, T, F)` for train/val/test in `temporal_splits.npz`.
    """
    splits_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    master_df = collect_all_record_csvs(custom_dir=custom_dir, processed_dir=processed_dir)
    master_csv = get_master_features_csv(processed_dir)
    master_df.to_csv(master_csv, index=False)

    effective_group = (
        "subject_id"
        if group_by == "subject_id" and master_df["subject_id"].nunique() >= 3
        else "recording_id"
    )
    df_train, df_val, df_test = build_group_splits(master_df, group_col=effective_group)

    split_paths = get_static_split_paths(splits_dir)
    df_train.to_csv(split_paths["train"], index=False)
    df_val.to_csv(split_paths["val"], index=False)
    df_test.to_csv(split_paths["test"], index=False)

    X_train_seq, y_train_seq, _ = build_sequence_windows(df_train, sequence_length, stride)
    X_val_seq, y_val_seq, _ = build_sequence_windows(df_val, sequence_length, stride)
    X_test_seq, y_test_seq, _ = build_sequence_windows(df_test, sequence_length, stride)

    temporal_path = get_temporal_split_path(splits_dir)
    np.savez_compressed(
        temporal_path,
        X_train=X_train_seq,
        y_train=y_train_seq,
        X_val=X_val_seq,
        y_val=y_val_seq,
        X_test=X_test_seq,
        y_test=y_test_seq,
        feature_names=np.array(POSTURE_FEATURE_NAMES, dtype=object),
        class_names=np.array(ACTIVITY_CLASSES, dtype=object),
    )

    summary = {
        "master_csv": str(master_csv),
        "group_column": effective_group,
        "total_frames": int(len(master_df)),
        "static_splits": {
            "train": int(len(df_train)),
            "val": int(len(df_val)),
            "test": int(len(df_test)),
        },
        "temporal_sequences": {
            "train": int(len(X_train_seq)),
            "val": int(len(X_val_seq)),
            "test": int(len(X_test_seq)),
            "sequence_length": sequence_length,
            "num_features": len(POSTURE_FEATURE_NAMES),
        },
        "class_distribution": {
            str(k): int(v) for k, v in master_df["label"].value_counts().to_dict().items()
        },
    }
    logger.info("Prepared dataset splits successfully: %s", summary)
    return summary


def get_dataset_statistics(
    custom_dir: Path = DATASET_CUSTOM_DIR,
    processed_dir: Path = DATASET_PROCESSED_DIR,
    splits_dir: Path = DATASET_SPLITS_DIR,
) -> dict[str, Any]:
    """Return current dataset counts and split readiness without raising if empty."""
    try:
        df = collect_all_record_csvs(custom_dir=custom_dir, processed_dir=processed_dir)
    except DatasetNotReadyError:
        return {
            "ready": False,
            "total_frames": 0,
            "total_recordings": 0,
            "total_subjects": 0,
            "class_distribution": {c: 0 for c in ACTIVITY_CLASSES},
            "sources": {},
            "splits_available": False,
        }

    split_paths = get_static_split_paths(splits_dir)
    splits_available = all(p.exists() for p in split_paths.values())
    counts = {c: 0 for c in ACTIVITY_CLASSES}
    for k, v in df["label"].value_counts().to_dict().items():
        counts[str(k)] = int(v)

    return {
        "ready": True,
        "total_frames": int(len(df)),
        "total_recordings": int(df["recording_id"].nunique()),
        "total_subjects": int(df["subject_id"].nunique()),
        "class_distribution": counts,
        "sources": {str(k): int(v) for k, v in df["source"].value_counts().to_dict().items()},
        "splits_available": splits_available,
        "images_available": int((df["image_path"].fillna("").astype(str) != "").sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare train/val/test static and sequence splits")
    parser.add_argument("--group-by", choices=["recording_id", "subject_id"], default="recording_id")
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQUENCE_LENGTH)
    parser.add_argument("--stride", type=int, default=DEFAULT_SEQUENCE_STRIDE)
    args = parser.parse_args()

    try:
        summary = prepare_all_splits(
            group_by=args.group_by,
            sequence_length=args.seq_len,
            stride=args.stride,
        )
        print(summary)
        return 0
    except DatasetNotReadyError as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
