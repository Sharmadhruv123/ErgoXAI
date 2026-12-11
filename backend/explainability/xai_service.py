"""
Unified XAI Orchestration Service (Phase 6).

Provides a clean interface for the Flask API and live pipeline to request LIME, SHAP,
and Grad-CAM explanations while gracefully handling untrained models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from backend.explainability.gradcam import CNNGradCAMExplainer
from backend.explainability.lime_explainer import IncompatibleExplainerError, TabularLIMEExplainer
from backend.explainability.shap_explainer import TabularSHAPExplainer
from backend.models.ann.model import ANNPostureClassifier
from backend.models.base import ModelNotTrainedError
from backend.models.cnn.model import CNNPostureClassifier
from backend.utils.config import DATASET_SPLITS_DIR, TRAINED_MODELS_DIR


class ExplainabilityService:
    """Coordinates LIME, SHAP, and Grad-CAM explainers across trained models."""

    def __init__(
        self,
        models_root: Path = TRAINED_MODELS_DIR,
        splits_dir: Path = DATASET_SPLITS_DIR,
    ) -> None:
        self.ann = ANNPostureClassifier(model_dir=models_root / "ann")
        self.cnn = CNNPostureClassifier(model_dir=models_root / "cnn")
        self.lime = TabularLIMEExplainer(ann_classifier=self.ann, splits_dir=splits_dir)
        self.shap = TabularSHAPExplainer(ann_classifier=self.ann, splits_dir=splits_dir)
        self.gradcam = CNNGradCAMExplainer(cnn_classifier=self.cnn)

    def explain_all(
        self,
        feature_vector: np.ndarray | None = None,
        frame_bgr: np.ndarray | None = None,
        include: tuple[str, ...] = ("lime", "shap", "gradcam"),
    ) -> dict[str, Any]:
        """
        Run requested XAI methods and return structured results or availability status.
        """
        response: dict[str, Any] = {}

        if "lime" in include:
            if feature_vector is None:
                response["lime"] = {"available": False, "reason": "No posture feature vector supplied."}
            else:
                try:
                    res = self.lime.explain(feature_vector)
                    response["lime"] = {"available": True, **res}
                except (ModelNotTrainedError, IncompatibleExplainerError) as exc:
                    response["lime"] = {"available": False, "reason": str(exc)}

        if "shap" in include:
            if feature_vector is None:
                response["shap"] = {"available": False, "reason": "No posture feature vector supplied."}
            else:
                try:
                    res = self.shap.explain(feature_vector)
                    response["shap"] = {"available": True, **res}
                except (ModelNotTrainedError, IncompatibleExplainerError) as exc:
                    response["shap"] = {"available": False, "reason": str(exc)}

        if "gradcam" in include:
            if frame_bgr is None:
                response["gradcam"] = {"available": False, "reason": "No webcam frame supplied."}
            else:
                try:
                    res = self.gradcam.explain(frame_bgr)
                    response["gradcam"] = {"available": True, **res}
                except (ModelNotTrainedError, IncompatibleExplainerError) as exc:
                    response["gradcam"] = {"available": False, "reason": str(exc)}

        return response
