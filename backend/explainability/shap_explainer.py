"""
SHAP Explainer for the ANN Tabular Posture Classifier (Phase 6).

Uses `shap.KernelExplainer` over real training background samples to compute
per-feature Shapley contributions (positive and negative) for ANN predictions.
Rejects incompatible model types (e.g. CNN, RNN/LSTM/GRU/Bi-LSTM).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

from backend.datasets.dataset_schema import get_static_split_paths
from backend.explainability.lime_explainer import IncompatibleExplainerError
from backend.features.posture_features import POSTURE_FEATURE_NAMES
from backend.models.ann.model import ANNPostureClassifier
from backend.models.base import ModelNotTrainedError
from backend.utils.config import ACTIVITY_CLASSES, DATASET_SPLITS_DIR, TRAINED_MODELS_DIR


class TabularSHAPExplainer:
    """Computes Shapley feature attributions for the ANN tabular classifier."""

    SUPPORTED_MODELS = frozenset({"ann"})

    def __init__(
        self,
        ann_classifier: ANNPostureClassifier | None = None,
        splits_dir: Path = DATASET_SPLITS_DIR,
    ) -> None:
        self.ann = ann_classifier or ANNPostureClassifier(model_dir=TRAINED_MODELS_DIR / "ann")
        self.splits_dir = splits_dir
        self._explainer: shap.KernelExplainer | None = None

    def _load_background(self) -> np.ndarray:
        bg_path = self.ann.model_dir / "ann_background_raw.npy"
        if bg_path.exists():
            bg = np.load(bg_path)
            if bg.ndim == 2 and len(bg) >= 5:
                return bg[:30].astype(np.float32)

        train_csv = get_static_split_paths(self.splits_dir)["train"]
        if train_csv.exists():
            df = pd.read_csv(train_csv)
            if not df.empty:
                return df[list(POSTURE_FEATURE_NAMES)].fillna(0.0).to_numpy(dtype=np.float32)[:30]

        raise ModelNotTrainedError(
            "SHAP requires the ANN training background distribution. Train the ANN model first."
        )

    def _ensure_ready(self) -> shap.KernelExplainer:
        if self.ann.model is None or self.ann.scaler is None:
            self.ann.load()
        if self._explainer is None:
            background = self._load_background()
            self._explainer = shap.KernelExplainer(self.ann.predict_proba, background)
        return self._explainer

    def explain(
        self,
        feature_vector: np.ndarray,
        model_key: str = "ann",
        nsamples: int = 120,
        top_k: int = 12,
    ) -> dict[str, Any]:
        """
        Compute positive and negative SHAP contributions for each posture feature.
        """
        if model_key.lower() not in self.SUPPORTED_MODELS:
            raise IncompatibleExplainerError(
                f"Tabular SHAP cannot be applied to '{model_key}'. "
                f"Supported tabular models: {sorted(self.SUPPORTED_MODELS)}."
            )

        explainer = self._ensure_ready()
        vec = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
        probs = self.ann.predict_proba(vec)[0]
        pred_idx = int(np.argmax(probs))
        pred_class = ACTIVITY_CLASSES[pred_idx]

        shap_vals = explainer.shap_values(vec, nsamples=nsamples, silent=True)

        # Normalize SHAP output across shap versions:
        # list of (1, F) per class OR 3D array (1, F, C)
        if isinstance(shap_vals, list):
            class_shap = np.asarray(shap_vals[pred_idx])[0]
        else:
            arr = np.asarray(shap_vals)
            if arr.ndim == 3:
                class_shap = arr[0, :, pred_idx]
            else:
                class_shap = arr[0]

        expected_val = explainer.expected_value
        if isinstance(expected_val, (list, np.ndarray)):
            base_value = float(np.asarray(expected_val).reshape(-1)[pred_idx])
        else:
            base_value = float(expected_val)

        items: list[dict[str, Any]] = []
        for idx, feat_name in enumerate(POSTURE_FEATURE_NAMES):
            sv = float(class_shap[idx])
            items.append(
                {
                    "feature": feat_name,
                    "feature_value": round(float(vec[0, idx]), 4),
                    "shap_value": round(sv, 5),
                    "abs_importance": round(abs(sv), 5),
                    "direction": "positive" if sv >= 0 else "negative",
                }
            )

        items_sorted = sorted(items, key=lambda x: x["abs_importance"], reverse=True)
        top_items = items_sorted[:top_k]

        top_pos = [x for x in top_items if x["shap_value"] > 0][:3]
        pos_desc = ", ".join(f"{x['feature']} ({x['shap_value']:+.3f})" for x in top_pos)
        summary = (
            f"SHAP attribution for '{pred_class}' (base={base_value:.3f}, pred={probs[pred_idx]:.3f}): "
            + (f"strongest positive drivers: {pos_desc}." if pos_desc else "no dominant positive shift.")
        )

        return {
            "method": "SHAP",
            "model": "ann",
            "predicted_class": pred_class,
            "confidence": round(float(probs[pred_idx]), 4),
            "base_value": round(base_value, 5),
            "features": top_items,
            "all_features": items_sorted,
            "summary": summary,
        }
