"""
Shared Temporal Sequence Model Pipeline (Phase 5: RNN, LSTM, GRU, Bi-LSTM).

Provides a single unified train / save / load / predict / evaluate pipeline for
3D sequence tensors `(N, T, F)` so all four temporal architectures share identical
preprocessing, train/val/test splits, and evaluation metrics.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

from backend.models.base import (
    ModelNotTrainedError,
    build_standard_keras_callbacks,
    load_temporal_sequence_splits,
    set_deterministic_seeds,
)
from backend.models.evaluation import evaluate_predictions, save_model_evaluation
from backend.utils.config import (
    ACTIVITY_CLASSES,
    DATASET_SPLITS_DIR,
    OUTPUTS_DIR,
    TRAINED_MODELS_DIR,
)


class TemporalSequenceClassifier(ABC):
    """Base class for RNN, LSTM, GRU, and Bi-LSTM sequence activity classifiers."""

    model_key: str = ""

    def __init__(self, model_dir: Path | None = None) -> None:
        if not self.model_key:
            raise ValueError("Subclasses must define `model_key`.")
        self.model_dir = model_dir or (TRAINED_MODELS_DIR / self.model_key)
        self.model_path = self.model_dir / f"{self.model_key}_model.keras"
        self.scaler_path = self.model_dir / f"{self.model_key}_scaler.joblib"
        self.meta_path = self.model_dir / f"{self.model_key}_metadata.json"

        self.model: tf.keras.Model | None = None
        self.scaler: StandardScaler | None = None
        self.sequence_length: int = 30
        self.num_features: int = 26
        self.class_names: tuple[str, ...] = ACTIVITY_CLASSES

    @abstractmethod
    def build_architecture(
        self,
        sequence_length: int,
        num_features: int,
        num_classes: int,
    ) -> tf.keras.Model:
        """Construct and compile the Keras recurrent model."""

    @staticmethod
    def _scale_sequences(
        X: np.ndarray,
        scaler: StandardScaler,
        fit: bool = False,
    ) -> np.ndarray:
        n_samples, seq_len, n_feat = X.shape
        flat = X.reshape(-1, n_feat)
        scaled_flat = scaler.fit_transform(flat) if fit else scaler.transform(flat)
        return scaled_flat.reshape(n_samples, seq_len, n_feat).astype(np.float32)

    def train_and_evaluate(
        self,
        splits_dir: Path = DATASET_SPLITS_DIR,
        outputs_dir: Path = OUTPUTS_DIR,
        epochs: int = 40,
        batch_size: int = 16,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Train on temporal sequence splits, persist artifacts, and evaluate on test set."""
        set_deterministic_seeds(seed)
        splits = load_temporal_sequence_splits(splits_dir)

        X_train, y_train = splits["X_train"], splits["y_train"]
        X_val = splits["X_val"] if len(splits["X_val"]) > 0 else X_train
        y_val = splits["y_val"] if len(splits["y_val"]) > 0 else y_train
        X_test, y_test = splits["X_test"], splits["y_test"]

        self.sequence_length = int(X_train.shape[1])
        self.num_features = int(X_train.shape[2])

        self.scaler = StandardScaler()
        X_train_s = self._scale_sequences(X_train, self.scaler, fit=True)
        X_val_s = self._scale_sequences(X_val, self.scaler, fit=False)
        X_test_s = self._scale_sequences(X_test, self.scaler, fit=False)

        self.model = self.build_architecture(
            sequence_length=self.sequence_length,
            num_features=self.num_features,
            num_classes=len(self.class_names),
        )
        history = self.model.fit(
            X_train_s,
            y_train,
            validation_data=(X_val_s, y_val),
            epochs=epochs,
            batch_size=min(batch_size, max(4, len(X_train_s))),
            callbacks=build_standard_keras_callbacks(monitor="val_loss"),
            verbose=0,
        )

        self.save(
            extra_meta={
                "sequence_length": self.sequence_length,
                "num_features": self.num_features,
                "epochs_trained": len(history.history.get("loss", [])),
                "train_sequences": int(len(X_train_s)),
                "val_sequences": int(len(X_val_s)),
                "parameters": int(self.model.count_params()),
            }
        )

        y_probs = self.model.predict(X_test_s, verbose=0)
        y_pred = np.argmax(y_probs, axis=1)

        artifact_bytes = self.model_path.stat().st_size + self.scaler_path.stat().st_size
        eval_result = evaluate_predictions(
            model_key=self.model_key,
            y_true=y_test,
            y_pred=y_pred,
            predict_fn=lambda: self.model.predict(X_test_s, verbose=0),
            n_samples_timed=len(X_test_s),
            artifact_size_bytes=artifact_bytes,
            extra_metadata={
                "sequence_length": self.sequence_length,
                "parameters": int(self.model.count_params()),
                "epochs_trained": len(history.history.get("loss", [])),
            },
        )
        save_model_evaluation(self.model_key, eval_result, outputs_dir=outputs_dir)
        return eval_result

    def save(self, extra_meta: dict[str, Any] | None = None) -> None:
        if self.model is None or self.scaler is None:
            raise ModelNotTrainedError(f"Cannot save {self.model_key} before training.")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model.save(self.model_path)
        joblib.dump(self.scaler, self.scaler_path)
        meta = {
            "model_key": self.model_key,
            "class_names": list(self.class_names),
            "sequence_length": self.sequence_length,
            "num_features": self.num_features,
            **(extra_meta or {}),
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load(self) -> "TemporalSequenceClassifier":
        if not self.model_path.exists() or not self.scaler_path.exists():
            raise ModelNotTrainedError(
                f"Trained {self.model_key.upper()} model not found in {self.model_dir}."
            )
        self.model = tf.keras.models.load_model(self.model_path)
        self.scaler = joblib.load(self.scaler_path)
        if self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.sequence_length = int(meta.get("sequence_length", self.sequence_length))
            self.num_features = int(meta.get("num_features", self.num_features))
        return self

    def predict_sequence(self, sequence: np.ndarray) -> dict[str, Any]:
        """Predict activity class and confidence for a single `(T, F)` sequence."""
        if self.model is None or self.scaler is None:
            self.load()
        arr = np.asarray(sequence, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.expand_dims(arr, axis=0)
        scaled = self._scale_sequences(arr, self.scaler, fit=False)
        probs = self.model.predict(scaled, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        return {
            "model": self.model_key,
            "predicted_class": self.class_names[pred_idx],
            "confidence": round(float(probs[pred_idx]), 4),
            "probabilities": {
                cls_name: round(float(probs[i]), 4)
                for i, cls_name in enumerate(self.class_names)
            },
        }
