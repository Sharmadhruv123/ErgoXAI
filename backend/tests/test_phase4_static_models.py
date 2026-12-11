"""Unit and end-to-end training tests for Phase 4 Static Models (ANN, KNN, CNN)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from backend.datasets.dataset_schema import DatasetNotReadyError, LANDMARK_COLUMNS, STATIC_CSV_COLUMNS
from backend.features.posture_features import POSTURE_FEATURE_NAMES
from backend.models.ann.model import ANNPostureClassifier
from backend.models.base import ModelNotTrainedError
from backend.models.cnn.model import CNNPostureClassifier
from backend.models.evaluation import load_all_model_evaluations
from backend.models.knn.model import KNNLandmarkClassifier
from backend.utils.config import ACTIVITY_CLASSES


def _build_static_test_splits(tmp_path: Path) -> tuple[Path, Path, Path]:
    splits_dir = tmp_path / "splits"
    img_dir = tmp_path / "images"
    outputs_dir = tmp_path / "outputs"
    models_dir = tmp_path / "models"
    splits_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)

    def make_df(split_name: str, per_class: int) -> pd.DataFrame:
        rows = []
        for c_idx, cls_name in enumerate(ACTIVITY_CLASSES):
            for s in range(per_class):
                row = {col: 0.0 for col in STATIC_CSV_COLUMNS}
                row["sample_id"] = f"{split_name}_{cls_name}_{s}"
                row["recording_id"] = f"{split_name}_rec_{c_idx}"
                row["subject_id"] = f"subj_{split_name}"
                row["source"] = "unit_test"
                row["label"] = cls_name
                row["frame_index"] = s
                row["timestamp_s"] = s * 0.1
                # Class-distinct deterministic geometry for testing learnability
                for f_i, f_name in enumerate(POSTURE_FEATURE_NAMES):
                    row[f_name] = float(c_idx * 2.0 + (f_i * 0.05) + (s * 0.01))
                for l_i, l_name in enumerate(LANDMARK_COLUMNS):
                    row[l_name] = 0.5 + (c_idx * 0.04) if (l_i % 4 == 0) else 0.5
                # Shoulder width non-zero
                row["left_shoulder_x"] = 0.35
                row["right_shoulder_x"] = 0.65

                img_path = img_dir / f"{split_name}_{c_idx}_{s}.jpg"
                img = np.full((128, 128, 3), fill_value=int((c_idx + 1) * 35), dtype=np.uint8)
                cv2.imwrite(str(img_path), img)
                row["image_path"] = str(img_path)
                rows.append(row)
        return pd.DataFrame(rows, columns=list(STATIC_CSV_COLUMNS))

    make_df("train", 6).to_csv(splits_dir / "static_train.csv", index=False)
    make_df("val", 2).to_csv(splits_dir / "static_val.csv", index=False)
    make_df("test", 2).to_csv(splits_dir / "static_test.csv", index=False)
    return splits_dir, outputs_dir, models_dir


def test_missing_splits_and_untrained_models(tmp_path: Path) -> None:
    ann = ANNPostureClassifier(model_dir=tmp_path / "ann")
    with pytest.raises(ModelNotTrainedError):
        ann.load()
    with pytest.raises(DatasetNotReadyError):
        ann.train_and_evaluate(splits_dir=tmp_path / "missing_splits", outputs_dir=tmp_path / "out")

    evals = load_all_model_evaluations(outputs_dir=tmp_path / "out")
    assert evals["ann"]["status"] == "Not evaluated"
    assert evals["cnn"]["accuracy"] is None


def test_ann_knn_cnn_train_save_load_predict_evaluate(tmp_path: Path) -> None:
    splits_dir, outputs_dir, models_dir = _build_static_test_splits(tmp_path)

    # 1. ANN
    ann = ANNPostureClassifier(model_dir=models_dir / "ann")
    ann_metrics = ann.train_and_evaluate(splits_dir=splits_dir, outputs_dir=outputs_dir, epochs=4)
    assert ann_metrics["status"] == "Evaluated"
    assert ann_metrics["test_samples"] == 12
    ann_reloaded = ANNPostureClassifier(model_dir=models_dir / "ann").load()
    pred_ann = ann_reloaded.predict_one(np.zeros(len(POSTURE_FEATURE_NAMES), dtype=np.float32))
    assert pred_ann["predicted_class"] in ACTIVITY_CLASSES

    # 2. KNN
    knn = KNNLandmarkClassifier(model_dir=models_dir / "knn")
    knn_metrics = knn.train_and_evaluate(splits_dir=splits_dir, outputs_dir=outputs_dir, candidate_k=(1, 3))
    assert knn_metrics["status"] == "Evaluated"
    assert "best_k" in knn_metrics["extra"]
    knn_reloaded = KNNLandmarkClassifier(model_dir=models_dir / "knn").load()
    pred_knn = knn_reloaded.predict_one(np.zeros(132, dtype=np.float32))
    assert pred_knn["predicted_class"] in ACTIVITY_CLASSES

    # 3. CNN
    cnn = CNNPostureClassifier(model_dir=models_dir / "cnn")
    cnn_metrics = cnn.train_and_evaluate(splits_dir=splits_dir, outputs_dir=outputs_dir, epochs=2, batch_size=8)
    assert cnn_metrics["status"] == "Evaluated"
    cnn_reloaded = CNNPostureClassifier(model_dir=models_dir / "cnn").load()
    pred_cnn = cnn_reloaded.predict_one(np.zeros((128, 128, 3), dtype=np.uint8))
    assert pred_cnn["predicted_class"] in ACTIVITY_CLASSES

    # Check evaluation registry
    all_evals = load_all_model_evaluations(outputs_dir=outputs_dir)
    assert all_evals["ann"]["status"] == "Evaluated"
    assert all_evals["knn"]["status"] == "Evaluated"
    assert all_evals["cnn"]["status"] == "Evaluated"
    assert all_evals["lstm"]["status"] == "Not evaluated"
