"""
External Dataset Adapters: COCO Keypoints & NTU RGB+D (Phase 3).

Important Scientific Note:
    Neither COCO Keypoints nor NTU RGB+D provides our 6 ergonomic posture labels
    ('correct_sitting', 'slouching', 'forward_leaning', 'neck_bending', 'standing',
    'arm_movement') automatically:
    - COCO Keypoints contains 17 2D person keypoints for general object/pose detection
      without ergonomic posture class labels.
    - NTU RGB+D contains 60/120 daily action classes (25 3D skeleton joints). Only a
      subset of NTU actions (e.g., standing up, sitting, hand waving) partially relate
      to our ergonomic taxonomy, and fine-grained postures like slouching or neck
      bending require explicit label mapping or custom webcam collection.

    Therefore, these adapters require an explicit label-mapping JSON file (or CLI
    mapping) and convert COCO-17 or NTU-25 skeletons into our canonical 33-landmark +
    26-feature schema cleanly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.datasets.dataset_schema import (
    STATIC_CSV_COLUMNS,
    validate_activity_label,
)
from backend.features.posture_features import PostureFeatureExtractor
from backend.utils.config import DATASET_PROCESSED_DIR
from backend.utils.logger import get_logger

logger = get_logger(__name__)

# COCO 17 keypoint indices -> MediaPipe 33 landmark indices
COCO_TO_MEDIAPIPE: dict[int, int] = {
    0: 0,   # nose
    1: 2,   # left_eye
    2: 5,   # right_eye
    3: 7,   # left_ear
    4: 8,   # right_ear
    5: 11,  # left_shoulder
    6: 12,  # right_shoulder
    7: 13,  # left_elbow
    8: 14,  # right_elbow
    9: 15,  # left_wrist
    10: 16, # right_wrist
    11: 23, # left_hip
    12: 24, # right_hip
    13: 25, # left_knee
    14: 26, # right_knee
    15: 27, # left_ankle
    16: 28, # right_ankle
}

# NTU RGB+D 25-joint (0-indexed) -> MediaPipe 33 landmark indices
# Note: NTU joint order (1-based in official docs, 0-based here):
# 2: neck, 3: head, 4: shoulder_left, 5: elbow_left, 6: wrist_left,
# 8: shoulder_right, 9: elbow_right, 10: wrist_right,
# 12: hip_left, 13: knee_left, 14: ankle_left,
# 16: hip_right, 17: knee_right, 18: ankle_right
NTU_TO_MEDIAPIPE: dict[int, int] = {
    3: 0,   # head -> nose approximation
    4: 11,  # left_shoulder
    8: 12,  # right_shoulder
    5: 13,  # left_elbow
    9: 14,  # right_elbow
    6: 15,  # left_wrist
    10: 16, # right_wrist
    12: 23, # left_hip
    16: 24, # right_hip
    13: 25, # left_knee
    17: 26, # right_knee
    14: 27, # left_ankle
    18: 28, # right_ankle
}


def convert_coco_keypoints_to_csv(
    annotations_json: Path,
    label_map_json: Path,
    images_dir: Path | None = None,
    output_csv: Path | None = None,
) -> pd.DataFrame:
    """
    Convert COCO person_keypoints JSON + explicit annotation-to-ergonomic label map
    into our standardized posture feature CSV.

    Args:
        annotations_json: Path to COCO `person_keypoints_*.json`.
        label_map_json: JSON mapping `str(image_id)` or `str(annotation_id)` -> ergonomic label.
        images_dir: Optional folder containing COCO images for `image_path` column.
        output_csv: Optional destination CSV path.
    """
    if not annotations_json.exists():
        raise FileNotFoundError(f"COCO annotations file not found: {annotations_json}")
    if not label_map_json.exists():
        raise FileNotFoundError(
            f"Explicit ergonomic label map JSON not found: {label_map_json}. "
            "COCO does not include ergonomic posture labels automatically."
        )

    coco_data = json.loads(annotations_json.read_text(encoding="utf-8"))
    label_map: dict[str, str] = json.loads(label_map_json.read_text(encoding="utf-8"))

    images_by_id: dict[int, dict[str, Any]] = {
        int(img["id"]): img for img in coco_data.get("images", [])
    }

    extractor = PostureFeatureExtractor()
    rows: list[dict[str, Any]] = []

    for ann in coco_data.get("annotations", []):
        ann_id = str(ann.get("id", ""))
        img_id = str(ann.get("image_id", ""))
        raw_label = label_map.get(ann_id) or label_map.get(img_id)
        if not raw_label:
            continue  # Skip unmapped annotations cleanly

        valid_label = validate_activity_label(raw_label)
        kps = ann.get("keypoints", [])
        if len(kps) != 17 * 3:
            continue

        img_meta = images_by_id.get(int(ann["image_id"]), {})
        img_w = float(img_meta.get("width", 640) or 640)
        img_h = float(img_meta.get("height", 480) or 480)

        mp_landmarks = np.zeros((33, 4), dtype=np.float32)
        for coco_idx, mp_idx in COCO_TO_MEDIAPIPE.items():
            kx, ky, kv = kps[coco_idx * 3 : coco_idx * 3 + 3]
            if kv > 0:
                mp_landmarks[mp_idx, 0] = float(kx) / img_w
                mp_landmarks[mp_idx, 1] = float(ky) / img_h
                mp_landmarks[mp_idx, 2] = 0.0  # COCO is 2D
                mp_landmarks[mp_idx, 3] = 1.0 if kv >= 2 else 0.6

        # Approximate ears from nose if ears are missing so neck inclination stays defined
        if mp_landmarks[7, 3] == 0.0 and mp_landmarks[0, 3] > 0.0:
            mp_landmarks[7, :3] = mp_landmarks[0, :3]
            mp_landmarks[7, 3] = 0.5
        if mp_landmarks[8, 3] == 0.0 and mp_landmarks[0, 3] > 0.0:
            mp_landmarks[8, :3] = mp_landmarks[0, :3]
            mp_landmarks[8, 3] = 0.5

        extractor.reset()
        meas = extractor.extract(mp_landmarks, timestamp_s=0.0)

        img_filename = img_meta.get("file_name", "")
        resolved_img_path = (
            str(images_dir / img_filename)
            if (images_dir is not None and img_filename)
            else ""
        )

        rec_id = f"coco_img_{img_id}"
        row: dict[str, Any] = {
            "sample_id": f"coco_{ann_id}",
            "recording_id": rec_id,
            "subject_id": f"coco_subj_{img_id}",
            "source": "coco_keypoints",
            "label": valid_label,
            "frame_index": 0,
            "timestamp_s": 0.0,
            "image_path": resolved_img_path,
        }
        row.update(meas.to_dict())
        lm_cols = STATIC_CSV_COLUMNS[len(row):]
        for col_name, val in zip(lm_cols, mp_landmarks.reshape(-1).tolist()):
            row[col_name] = round(float(val), 6)
        rows.append(row)

    df = pd.DataFrame(rows, columns=list(STATIC_CSV_COLUMNS))
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        logger.info("Exported %d mapped COCO Keypoints samples to %s", len(df), output_csv)
    return df


def parse_ntu_skeleton_file(skeleton_path: Path) -> np.ndarray:
    """
    Parse an NTU RGB+D `.skeleton` text file for the primary tracked body.

    Returns:
        Array of shape (num_frames, 25, 3) containing 3D (x, y, z) joint coordinates.
    """
    if not skeleton_path.exists():
        raise FileNotFoundError(f"NTU skeleton file not found: {skeleton_path}")

    lines = skeleton_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if not lines:
        return np.empty((0, 25, 3), dtype=np.float32)

    cursor = 0
    num_frames = int(lines[cursor].strip())
    cursor += 1
    frames: list[np.ndarray] = []

    for _ in range(num_frames):
        if cursor >= len(lines):
            break
        num_bodies = int(lines[cursor].strip())
        cursor += 1
        primary_joints: np.ndarray | None = None

        for b_idx in range(num_bodies):
            if cursor >= len(lines):
                break
            cursor += 1  # body metadata line
            num_joints = int(lines[cursor].strip())
            cursor += 1
            joints = np.zeros((25, 3), dtype=np.float32)
            for j_idx in range(num_joints):
                if cursor >= len(lines):
                    break
                parts = lines[cursor].strip().split()
                cursor += 1
                if j_idx < 25 and len(parts) >= 3:
                    joints[j_idx] = [float(parts[0]), float(parts[1]), float(parts[2])]
            if b_idx == 0:
                primary_joints = joints

        if primary_joints is not None:
            frames.append(primary_joints)

    return np.stack(frames, axis=0) if frames else np.empty((0, 25, 3), dtype=np.float32)


def convert_ntu_directory_to_csv(
    ntu_dir: Path,
    action_label_map: dict[str, str],
    fps: float = 30.0,
    output_csv: Path | None = None,
) -> pd.DataFrame:
    """
    Convert NTU RGB+D `.skeleton` files into our posture feature CSV using an explicit
    action-code-to-ergonomic-label dictionary (e.g., {"A009": "standing", "A023": "arm_movement"}).
    """
    if not ntu_dir.exists():
        raise FileNotFoundError(f"NTU RGB+D directory not found: {ntu_dir}")

    skeleton_files = sorted(ntu_dir.rglob("*.skeleton"))
    extractor = PostureFeatureExtractor()
    rows: list[dict[str, Any]] = []

    for sk_file in skeleton_files:
        stem = sk_file.stem  # Typical format: S001C001P001R001A009
        action_code = None
        if "A" in stem:
            idx = stem.rfind("A")
            action_code = stem[idx : idx + 4]

        raw_label = action_label_map.get(action_code or "")
        if not raw_label:
            continue

        valid_label = validate_activity_label(raw_label)
        subject_id = "ntu_unknown"
        if "P" in stem:
            p_idx = stem.find("P")
            subject_id = f"ntu_{stem[p_idx : p_idx + 4]}"

        seq_3d = parse_ntu_skeleton_file(sk_file)
        if len(seq_3d) == 0:
            continue

        extractor.reset()
        dt = 1.0 / max(fps, 1.0)
        for frame_i, joints in enumerate(seq_3d):
            mp_landmarks = np.zeros((33, 4), dtype=np.float32)
            # NTU +Y is upward; invert Y to match image normalized +Y downward convention
            for ntu_j, mp_i in NTU_TO_MEDIAPIPE.items():
                x, y, z = joints[ntu_j]
                mp_landmarks[mp_i, 0] = 0.5 + float(x) * 0.3
                mp_landmarks[mp_i, 1] = 0.5 - float(y) * 0.3
                mp_landmarks[mp_i, 2] = float(z) * 0.3
                mp_landmarks[mp_i, 3] = 0.95

            # Mirror head onto ear landmarks so neck vector is populated
            mp_landmarks[7, :3] = mp_landmarks[0, :3]
            mp_landmarks[7, 3] = 0.8
            mp_landmarks[8, :3] = mp_landmarks[0, :3]
            mp_landmarks[8, 3] = 0.8

            ts_s = frame_i * dt
            meas = extractor.extract(mp_landmarks, timestamp_s=ts_s)
            row: dict[str, Any] = {
                "sample_id": f"{stem}_f{frame_i:05d}",
                "recording_id": stem,
                "subject_id": subject_id,
                "source": "ntu_rgbd",
                "label": valid_label,
                "frame_index": frame_i,
                "timestamp_s": round(ts_s, 4),
                "image_path": "",
            }
            row.update(meas.to_dict())
            lm_cols = STATIC_CSV_COLUMNS[len(row):]
            for col_name, val in zip(lm_cols, mp_landmarks.reshape(-1).tolist()):
                row[col_name] = round(float(val), 6)
            rows.append(row)

    df = pd.DataFrame(rows, columns=list(STATIC_CSV_COLUMNS))
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        logger.info("Exported %d mapped NTU RGB+D frames to %s", len(df), output_csv)
    return df
