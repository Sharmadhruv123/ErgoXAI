"""Unit and integration tests for Phase 6: LIME, SHAP, and Grad-CAM XAI."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from backend.datasets.dataset_schema import LANDMARK_COLUMNS, STATIC_CSV_COLUMNS
from backend.explainability.gradcam import CNNGradCAMExplainer
from backend.explainability.lime_explainer import IncompatibleExplainerError, TabularLIMEExplainer
from backend.explainability.shap_explainer import TabularSHAPExplainer
from backend.explainability.xai_service import ExplainabilityService
from backend.features.posture_features import POSTURE_FEATURE_NAMES
from backend.models.ann.model import ANNPostureClassifier
from backend.models.cnn.model import CNNPostureClassifier
from backend.utils.config import ACTIVITY_CLASSES


def _train_xai_fixtures(tmp_path: Path) -> tuple[Path, Path, Path]:
    splits_dir = tmp_path / "splits"
    img_dir = tmp_path / "images"
    outputs_dir = tmp_path / "outputs"
    models_root = tmp_path / "models"
    splits_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)

    rows = []
    for c_idx, cls_name in enumerate(ACTIVITY_CLASSES):
        for s in range(5):
            row = {col: 0.0 for col in STATIC_CSV_COLUMNS}
            row["sample_id"] = f"{cls_name}_{s}"
            row["recording_id"] = f"rec_{c_idx}"
            row["subject_id"] = "subj_1"
            row["source"] = "xai_test"
            row["label"] = cls_name
            row["frame_index"] = s
            row["timestamp_s"] = s * 0.1
            for f_i, f_name in enumerate(POSTURE_FEATURE_NAMES):
                row[f_name] = float(c_idx * 3.0 + f_i * 0.1 + s * 0.05)
            for l_name in LANDMARK_COLUMNS:
                row[l_name] = 0.5
            img_p = img_dir / f"{c_idx}_{s}.jpg"
            img = np.full((128, 128, 3), fill_value=30 * (c_idx + 1), dtype=np.uint8)
            cv2.rectangle(img, (32, 20), (96, 110), (255, 255, 255), -1)
            cv2.imwrite(str(img_p), img)
            row["image_path"] = str(img_p)
            rows.append(row)

    df = pd.DataFrame(rows, columns=list(STATIC_CSV_COLUMNS))
    df.to_csv(splits_dir / "static_train.csv", index=False)
    df.to_csv(splits_dir / "static_val.csv", index=False)
    df.to_csv(splits_dir / "static_test.csv", index=False)

    ann = ANNPostureClassifier(model_dir=models_root / "ann")
    ann.train_and_evaluate(splits_dir=splits_dir, outputs_dir=outputs_dir, epochs=3)

    cnn = CNNPostureClassifier(model_dir=models_root / "cnn")
    cnn.train_and_evaluate(splits_dir=splits_dir, outputs_dir=outputs_dir, epochs=2, batch_size=8)

    return splits_dir, models_root, img_dir


def test_lime_shap_gradcam_real_explanations_and_type_guards(tmp_path: Path) -> None:
    splits_dir, models_root, _ = _train_xai_fixtures(tmp_path)

    sample_vec = np.array([3.0 + i * 0.1 for i in range(len(POSTURE_FEATURE_NAMES))], dtype=np.float32)
    sample_frame = np.full((128, 128, 3), 90, dtype=np.uint8)
    cv2.rectangle(sample_frame, (32, 20), (96, 110), (255, 255, 255), -1)

    ann = ANNPostureClassifier(model_dir=models_root / "ann").load()
    cnn = CNNPostureClassifier(model_dir=models_root / "cnn").load()

    # LIME
    lime_exp = TabularLIMEExplainer(ann_classifier=ann, splits_dir=splits_dir)
    lime_res = lime_exp.explain(sample_vec, num_features=6, num_samples=150)
    assert lime_res["method"] == "LIME"
    assert lime_res["predicted_class"] in ACTIVITY_CLASSES
    assert len(lime_res["contributions"]) == 6

    # SHAP
    shap_exp = TabularSHAPExplainer(ann_classifier=ann, splits_dir=splits_dir)
    shap_res = shap_exp.explain(sample_vec, nsamples=60, top_k=8)
    assert shap_res["method"] == "SHAP"
    assert len(shap_res["features"]) == 8
    assert shap_res["predicted_class"] == lime_res["predicted_class"]

    # Grad-CAM
    gradcam_exp = CNNGradCAMExplainer(cnn_classifier=cnn)
    gc_res = gradcam_exp.explain(sample_frame)
    assert gc_res["method"] == "Grad-CAM"
    assert gc_res["overlay_image"].startswith("data:image/jpeg;base64,")
    assert gc_res["dominant_region"] in gc_res["region_attention"]

    # Incompatible model-type guards
    with pytest.raises(IncompatibleExplainerError):
        lime_exp.explain(sample_vec, model_key="cnn")
    with pytest.raises(IncompatibleExplainerError):
        shap_exp.explain(sample_vec, model_key="lstm")
    with pytest.raises(IncompatibleExplainerError):
        gradcam_exp.explain(sample_frame, model_key="ann")

    # Service facade
    svc = ExplainabilityService(models_root=models_root, splits_dir=splits_dir)
    bundle = svc.explain_all(feature_vector=sample_vec, frame_bgr=sample_frame)
    assert bundle["lime"]["available"] is True
    assert bundle["shap"]["available"] is True
    assert bundle["gradcam"]["available"] is True
