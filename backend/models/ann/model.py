"""
Model A: Artificial Neural Network (ANN) for Static Posture Classification.

Input: 26 normalized posture measurements (`POSTURE_FEATURE_NAMES`).
Architecture: Lightweight MLP (64 -> 32 -> 6) with BatchNorm and Dropout,
optimized for fast CPU training and real-time inference on 16 GB RAM.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

from backend.features.posture_features import POSTURE_FEATURE_NAMES
from backend.models.base import (
    ModelNotTrainedError,
    build_standard_keras_callbacks,
    encode_labels,
    extract_posture_feature_matrix,
    load_static_feature_splits,
    set_deterministic_seeds,
)
from backend.models.evaluation import evaluate_predictions, save_model_evaluation
from backend.utils.config import (
    ACTIVITY_CLASSES,
    DATASET_SPLITS_DIR,
    OUTPUTS_DIR,
    TRAINED_MODELS_DIR,
)
from backend.utils.logger import get_logger

logger = get_logger(__name__)


class ANNPostureClassifier:
    """Trainable, persistable, and XAI-compatible ANN posture classifier."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = model_dir or (TRAINED_MODELS_DIR / "ann")
        self.model_path = self.model_dir / "ann_model.keras"
        self.scaler_path = self.model_dir / "ann_scaler.joblib"
        self.meta_path = self.model_dir / "ann_metadata.json"

        self.model: tf.keras.Model | None = None
        self.scaler: StandardScaler | None = None
        self.feature_names: tuple[str, ...] = POSTURE_FEATURE_NAMES
        self.class_names: tuple[str, ...] = ACTIVITY_CLASSES

    @staticmethod
    def build_architecture(input_dim: int, num_classes: int) -> tf.keras.Model:
        inputs = tf.keras.Input(shape=(input_dim,), name="posture_features")
        x = tf.keras.layers.Dense(64, activation="relu", name="dense_1")(inputs)
        x = tf.keras.layers.BatchNormalization(name="bn_1")(x)
        x = tf.keras.layers.Dropout(0.25, name="drop_1")(x)
        x = tf.keras.layers.Dense(32, activation="relu", name="dense_2")(x)
        x = tf.keras.layers.Dropout(0.20, name="drop_2")(x)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="probabilities")(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="ergonomic_ann_mlp")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def train_and_evaluate(
        self,
        splits_dir: Path = DATASET_SPLITS_DIR,
        outputs_dir: Path = OUTPUTS_DIR,
        epochs: int = 50,
        batch_size: int = 32,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Train ANN on static train/val splits, save weights, and evaluate on test split."""
        set_deterministic_seeds(seed)
        df_train, df_val, df_test = load_static_feature_splits(splits_dir)

        X_train = extract_posture_feature_matrix(df_train)
        y_train = encode_labels(df_train["label"])
        X_val = extract_posture_feature_matrix(df_val) if not df_val.empty else X_train
        y_val = encode_labels(df_val["label"]) if not df_val.empty else y_train
        X_test = extract_posture_feature_matrix(df_test)
        y_test = encode_labels(df_test["label"])

        self.scaler = StandardScaler()
        X_train_s = self.scaler.fit_transform(X_train)
        X_val_s = self.scaler.transform(X_val)
        X_test_s = self.scaler.transform(X_test)

        self.model = self.build_architecture(X_train_s.shape[1], len(self.class_names))
        history = self.model.fit(
            X_train_s,
            y_train,
            validation_data=(X_val_s, y_val),
            epochs=epochs,
            batch_size=min(batch_size, max(8, len(X_train_s))),
            callbacks=build_standard_keras_callbacks(monitor="val_loss"),
            verbose=0,
        )

        self.save(
            extra_meta={
                "epochs_trained": len(history.history.get("loss", [])),
                "train_samples": int(len(X_train_s)),
                "val_samples": int(len(X_val_s)),
                "final_val_accuracy": round(float(history.history.get("val_accuracy", [0.0])[-1]), 4),
            }
        )

        # Save background sample for fast SHAP KernelExplainer initialization
        bg_count = min(100, len(X_train))
        np.save(self.model_dir / "ann_background_raw.npy", X_train[:bg_count])

        y_probs = self.model.predict(X_test_s, verbose=0)
        y_pred = np.argmax(y_probs, axis=1)

        artifact_bytes = self.model_path.stat().st_size + self.scaler_path.stat().st_size
        eval_result = evaluate_predictions(
            model_key="ann",
            y_true=y_test,
            y_pred=y_pred,
            predict_fn=lambda: self.model.predict(X_test_s, verbose=0),
            n_samples_timed=len(X_test_s),
            artifact_size_bytes=artifact_bytes,
            extra_metadata={"epochs_trained": len(history.history.get("loss", []))},
        )
        save_model_evaluation("ann", eval_result, outputs_dir=outputs_dir)
        return eval_result

    def save(self, extra_meta: dict[str, Any] | None = None) -> None:
        if self.model is None or self.scaler is None:
            raise ModelNotTrainedError("Cannot save ANN model before training.")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model.save(self.model_path)
        joblib.dump(self.scaler, self.scaler_path)
        meta = {
            "feature_names": list(self.feature_names),
            "class_names": list(self.class_names),
            **(extra_meta or {}),
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load(self) -> "ANNPostureClassifier":
        if not self.model_path.exists() or not self.scaler_path.exists():
            raise ModelNotTrainedError(
                f"Trained ANN model not found in {self.model_dir}. Train the ANN model first."
            )
        self.model = tf.keras.models.load_model(self.model_path)
        self.scaler = joblib.load(self.scaler_path)
        return self

    def predict_proba(self, feature_matrix: np.ndarray) -> np.ndarray:
        """Predict class probabilities for unscaled feature vectors `(N, 26)`."""
        if self.model is None or self.scaler is None:
            self.load()
        arr = np.atleast_2d(np.asarray(feature_matrix, dtype=np.float32))
        scaled = self.scaler.transform(arr)
        return self.model.predict(scaled, verbose=0)

    def predict_one(self, feature_vector: np.ndarray) -> dict[str, Any]:
        """Predict posture class and confidence for a single 26-feature vector."""
        probs = self.predict_proba(feature_vector.reshape(1, -1))[0]
        pred_idx = int(np.argmax(probs))
        return {
            "model": "ann",
            "predicted_class": self.class_names[pred_idx],
            "confidence": round(float(probs[pred_idx]), 4),
            "probabilities": {
                cls_name: round(float(probs[i]), 4)
                for i, cls_name in enumerate(self.class_names)
            },
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate ANN posture classifier")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    clf = ANNPostureClassifier()
    metrics = clf.train_and_evaluate(epochs=args.epochs, batch_size=args.batch_size)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
