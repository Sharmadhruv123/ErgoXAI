"""Unit tests for Phase 3: Dataset Adapters, Windowing, and Leakage-Free Splitting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.datasets.dataset_schema import DatasetNotReadyError, STATIC_CSV_COLUMNS
from backend.datasets.external_adapters import (
    convert_coco_keypoints_to_csv,
    convert_ntu_directory_to_csv,
)
from backend.datasets.preprocessor import (
    build_group_splits,
    build_sequence_windows,
    get_dataset_statistics,
    prepare_all_splits,
)
from backend.features.posture_features import POSTURE_FEATURE_NAMES
from backend.utils.config import ACTIVITY_CLASSES


def _make_sample_csv(path: Path, recording_id: str, subject_id: str, label: str, n_frames: int = 35) -> None:
    rows = []
    for i in range(n_frames):
        row = {col: 0.0 for col in STATIC_CSV_COLUMNS}
        row["sample_id"] = f"{recording_id}_f{i:05d}"
        row["recording_id"] = recording_id
        row["subject_id"] = subject_id
        row["source"] = "test_fixture"
        row["label"] = label
        row["frame_index"] = i
        row["timestamp_s"] = i / 30.0
        row["image_path"] = ""
        row["neck_inclination_deg"] = 10.0 + (i * 0.1)
        rows.append(row)
    pd.DataFrame(rows, columns=list(STATIC_CSV_COLUMNS)).to_csv(path, index=False)


def test_empty_dataset_returns_not_ready(tmp_path: Path) -> None:
    stats = get_dataset_statistics(
        custom_dir=tmp_path / "custom",
        processed_dir=tmp_path / "processed",
        splits_dir=tmp_path / "splits",
    )
    assert stats["ready"] is False
    with pytest.raises(DatasetNotReadyError):
        prepare_all_splits(
            custom_dir=tmp_path / "custom",
            processed_dir=tmp_path / "processed",
            splits_dir=tmp_path / "splits",
        )


def test_group_splits_have_zero_recording_leakage(tmp_path: Path) -> None:
    custom_dir = tmp_path / "custom"
    processed_dir = tmp_path / "processed"
    splits_dir = tmp_path / "splits"
    custom_dir.mkdir(parents=True)

    for idx, cls_name in enumerate(ACTIVITY_CLASSES):
        _make_sample_csv(
            custom_dir / f"rec_{idx}.csv",
            recording_id=f"rec_{idx}",
            subject_id=f"subj_{idx}",
            label=cls_name,
            n_frames=35,
        )

    summary = prepare_all_splits(
        custom_dir=custom_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        sequence_length=15,
        stride=5,
    )
    assert summary["total_frames"] == 6 * 35

    train_df = pd.read_csv(splits_dir / "static_train.csv")
    val_df = pd.read_csv(splits_dir / "static_val.csv")
    test_df = pd.read_csv(splits_dir / "static_test.csv")

    train_recs = set(train_df["recording_id"])
    val_recs = set(val_df["recording_id"])
    test_recs = set(test_df["recording_id"])

    assert train_recs.isdisjoint(val_recs)
    assert train_recs.isdisjoint(test_recs)
    assert val_recs.isdisjoint(test_recs)

    npz = np.load(splits_dir / "temporal_splits.npz", allow_pickle=True)
    assert npz["X_train"].shape[1:] == (15, len(POSTURE_FEATURE_NAMES))


def test_coco_adapter_requires_explicit_mapping(tmp_path: Path) -> None:
    coco_json = tmp_path / "coco.json"
    map_json = tmp_path / "map.json"
    coco_payload = {
        "images": [{"id": 1, "file_name": "img1.jpg", "width": 640, "height": 480}],
        "annotations": [
            {
                "id": 101,
                "image_id": 1,
                "keypoints": [
                    320, 100, 2, 310, 90, 2, 330, 90, 2, 300, 100, 2, 340, 100, 2,
                    260, 180, 2, 380, 180, 2, 240, 250, 2, 400, 250, 2, 240, 310, 2, 400, 310, 2,
                    280, 320, 2, 360, 320, 2, 280, 410, 2, 360, 410, 2, 280, 470, 2, 360, 470, 2,
                ],
            }
        ],
    }
    coco_json.write_text(json.dumps(coco_payload), encoding="utf-8")
    map_json.write_text(json.dumps({"101": "standing"}), encoding="utf-8")

    df = convert_coco_keypoints_to_csv(coco_json, map_json)
    assert len(df) == 1
    assert df.loc[0, "label"] == "standing"
    assert df.loc[0, "source"] == "coco_keypoints"


def test_ntu_adapter_parses_skeleton_file(tmp_path: Path) -> None:
    ntu_dir = tmp_path / "ntu"
    ntu_dir.mkdir()
    sk_file = ntu_dir / "S001C001P001R001A009.skeleton"
    # Minimal 1-frame, 1-body, 25-joint NTU skeleton text
    lines = ["1", "1", "7200000 0 0 0 0 0 0 0 0 0", "25"]
    for j in range(25):
        y = 0.4 if j == 3 else (0.1 if j in (4, 8) else -0.2)
        x = -0.2 if j in (4, 5, 6, 12) else (0.2 if j in (8, 9, 10, 16) else 0.0)
        lines.append(f"{x} {y} 2.0 0 0 0 0 0 0 0 0 0")
    sk_file.write_text("\n".join(lines), encoding="utf-8")

    df = convert_ntu_directory_to_csv(ntu_dir, action_label_map={"A009": "standing"})
    assert len(df) == 1
    assert df.loc[0, "label"] == "standing"
    assert df.loc[0, "subject_id"] == "ntu_P001"
