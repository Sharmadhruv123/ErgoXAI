"""
LIME Tabular Explainer for the ANN Posture Classifier (Phase 6).

Strictly restricted to tabular posture-feature models (ANN). Raises
IncompatibleExplainerError if invoked on incompatible architectures (e.g., CNN, RNN).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from backend.datasets.dataset_schema import get_static_split_paths
from backend.features.posture_features import POSTURE_FEATURE_NAMES
from backend.models.ann.model import ANNPostureClassifier
from backend.models.base import ModelNotTrainedError
from backend.utils.config import ACTIVITY_CLASSES, DATASET_SPLITS_DIR, TRAINED_MODELS_DIR


class IncompatibleExplainerError(TypeError):
    """Raised when an XAI method is applied to an incompatible model architecture."""


class TabularLIMEExplainer:
    """Computes local surrogate LIME explanations for individual ANN predictions."""

    SUPPORTED_MODELS = frozenset({"ann"})

    def __init__(
        self,
        ann_classifier: ANNPostureClassifier | None = None,
        splits_dir: Path = DATASET_SPLITS_DIR,
    ) -> None:
        self.ann = ann_classifier or ANNPostureClassifier(model_dir=TRAINED_MODELS_DIR / "ann")
        self.splits_dir = splits_dir
        self._explainer: LimeTabularExplainer | None = None

    def _load_background(self) -> np.ndarray:
        bg_path = self.ann.model_dir / "ann_background_raw.npy"
        if bg_path.exists():
            bg = np.load(bg_path)
            if bg.ndim == 2 and len(bg) >= 5:
                return bg.astype(np.float32)

        train_csv = get_static_split_paths(self.splits_dir)["train"]
        if train_csv.exists():
            df = pd.read_csv(train_csv)
            if not df.empty:
                return df[list(POSTURE_FEATURE_NAMES)].fillna(0.0).to_numpy(dtype=np.float32)[:200]

        raise ModelNotTrainedError(
            "LIME requires the ANN training background distribution. Train the ANN model first."
        )

    def _ensure_ready(self) -> LimeTabularExplainer:
        if self.ann.model is None or self.ann.scaler is None:
            self.ann.load()
        if self._explainer is None:
            background = self._load_background()
            self._explainer = LimeTabularExplainer(
                training_data=background,
                feature_names=list(POSTURE_FEATURE_NAMES),
                class_names=list(ACTIVITY_CLASSES),
                mode="classification",
                discretize_continuous=True,
                random_state=42,
            )
        return self._explainer

    def explain(
        self,
        feature_vector: np.ndarray,
        model_key: str = "ann",
        num_features: int = 10,
        num_samples: int = 400,
    ) -> dict[str, Any]:
        """Generate a real LIME explanation for a single 26-feature posture vector."""
        if model_key.lower() not in self.SUPPORTED_MODELS:
            raise IncompatibleExplainerError(
                f"Tabular LIME cannot be applied to '{model_key}'. "
                f"Supported tabular models: {sorted(self.SUPPORTED_MODELS)}."
            )

        explainer = self._ensure_ready()
        vec = np.asarray(feature_vector, dtype=np.float32).reshape(-1)
        probs = self.ann.predict_proba(vec.reshape(1, -1))[0]
        pred_idx = int(np.argmax(probs))
        pred_class = ACTIVITY_CLASSES[pred_idx]

        exp = explainer.explain_instance(
            data_row=vec,
            predict_fn=self.ann.predict_proba,
            labels=(pred_idx,),
            num_features=min(num_features, len(POSTURE_FEATURE_NAMES)),
            num_samples=num_samples,
        )

        raw_list = exp.as_list(label=pred_idx)
        contributions: list[dict[str, Any]] = []
        for condition, weight in raw_list:
            matched_feature = next(
                (f for f in POSTURE_FEATURE_NAMES if f in condition),
                condition,
            )
            contributions.append(
                {
                    "feature": matched_feature,
                    "rule": condition,
                    "weight": round(float(weight), 5),
                    "direction": "supports" if weight >= 0 else "opposes",
                }
            )

        top_supporting = [c for c in contributions if c["weight"] > 0][:3]
        summary_parts = [f"{c['rule']} ({c['weight']:+.3f})" for c in top_supporting]
        reason = (
            f"Predicted '{pred_class}' ({probs[pred_idx]*100:.1f}%) primarily driven by: "
            + (", ".join(summary_parts) if summary_parts else "balanced posture profile.")
        )

        return {
            "method": "LIME",
            "model": "ann",
            "predicted_class": pred_class,
            "confidence": round(float(probs[pred_idx]), 4),
            "contributions": contributions,
            "summary": reason,
        }
