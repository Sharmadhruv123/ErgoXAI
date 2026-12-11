"""
Grad-CAM Visual Explainer for the CNN Posture Classifier (Phase 6).

Strictly restricted to the CNN architecture (`CNNPostureClassifier`) targeting the
`gradcam_target_conv` convolutional layer. Generates spatial activation heatmaps,
overlays them onto the original webcam frame, and summarizes active body regions.
"""

from __future__ import annotations

import base64
from typing import Any

import cv2
import numpy as np
import tensorflow as tf

from backend.explainability.lime_explainer import IncompatibleExplainerError
from backend.models.cnn.model import CNNPostureClassifier, GRADCAM_TARGET_LAYER
from backend.utils.config import ACTIVITY_CLASSES, TRAINED_MODELS_DIR


def _encode_bgr_to_base64(frame_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("Failed to encode image buffer to JPEG.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class CNNGradCAMExplainer:
    """Gradient-weighted Class Activation Mapping (Grad-CAM) for CNN frames."""

    SUPPORTED_MODELS = frozenset({"cnn"})

    def __init__(self, cnn_classifier: CNNPostureClassifier | None = None) -> None:
        self.cnn = cnn_classifier or CNNPostureClassifier(model_dir=TRAINED_MODELS_DIR / "cnn")
        self._grad_model: tf.keras.Model | None = None

    def _ensure_ready(self) -> tf.keras.Model:
        if self.cnn.model is None:
            self.cnn.load()
        if self._grad_model is None:
            conv_layer = self.cnn.model.get_layer(GRADCAM_TARGET_LAYER)
            self._grad_model = tf.keras.Model(
                inputs=self.cnn.model.inputs,
                outputs=[conv_layer.output, self.cnn.model.output],
            )
        return self._grad_model

    def explain(
        self,
        frame_bgr: np.ndarray,
        model_key: str = "cnn",
        alpha: float = 0.45,
    ) -> dict[str, Any]:
        """
        Compute Grad-CAM heatmap overlay and regional importance for a webcam frame.
        """
        if model_key.lower() not in self.SUPPORTED_MODELS:
            raise IncompatibleExplainerError(
                f"Grad-CAM is only compatible with the CNN architecture, not '{model_key}'."
            )
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame for Grad-CAM cannot be empty.")

        grad_model = self._ensure_ready()
        preprocessed = self.cnn.preprocess_bgr_frame(frame_bgr)
        input_tensor = tf.convert_to_tensor(np.expand_dims(preprocessed, axis=0), dtype=tf.float32)

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(input_tensor, training=False)
            pred_idx = int(tf.argmax(predictions[0]).numpy())
            class_channel = predictions[:, pred_idx]

        grads = tape.gradient(class_channel, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_map = conv_outputs[0]

        heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1).numpy()
        heatmap = np.maximum(heatmap, 0.0)
        max_val = float(np.max(heatmap))
        if max_val > 1e-8:
            heatmap = heatmap / max_val
        else:
            heatmap = np.zeros_like(heatmap, dtype=np.float32)

        h, w = frame_bgr.shape[:2]
        heatmap_resized = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        heatmap_uint8 = np.uint8(np.clip(heatmap_resized * 255.0, 0, 255))
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        overlay_bgr = cv2.addWeighted(frame_bgr, 1.0 - alpha, heatmap_color, alpha, 0)

        # Compute regional activation summary (Upper/Head, Middle/Torso, Lower/Hip-Desk)
        third = max(1, h // 3)
        upper_score = float(np.mean(heatmap_resized[:third, :]))
        middle_score = float(np.mean(heatmap_resized[third : 2 * third, :]))
        lower_score = float(np.mean(heatmap_resized[2 * third :, :]))
        regions = {
            "upper_head_neck": round(upper_score, 4),
            "middle_shoulders_torso": round(middle_score, 4),
            "lower_hips_arms": round(lower_score, 4),
        }
        dominant_region = max(regions, key=regions.get)

        probs = predictions[0].numpy()
        pred_class = ACTIVITY_CLASSES[pred_idx]
        region_labels = {
            "upper_head_neck": "upper frame (head & neck region)",
            "middle_shoulders_torso": "middle frame (shoulders & torso region)",
            "lower_hips_arms": "lower frame (hips & lower arms region)",
        }

        return {
            "method": "Grad-CAM",
            "model": "cnn",
            "target_layer": GRADCAM_TARGET_LAYER,
            "predicted_class": pred_class,
            "confidence": round(float(probs[pred_idx]), 4),
            "region_attention": regions,
            "dominant_region": dominant_region,
            "overlay_image": _encode_bgr_to_base64(overlay_bgr),
            "heatmap_image": _encode_bgr_to_base64(heatmap_color),
            "summary": (
                f"CNN predicted '{pred_class}' ({probs[pred_idx]*100:.1f}%) with strongest "
                f"spatial activation in the {region_labels[dominant_region]}."
            ),
        }
