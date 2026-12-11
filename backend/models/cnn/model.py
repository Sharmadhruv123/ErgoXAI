"""
Model C: Convolutional Neural Network (CNN) for Frame-Based Posture Classification.

Input: 128x128 RGB webcam frames (`image_path` from static splits).
Includes a dedicated final convolutional layer named `gradcam_target_conv` so Grad-CAM
can extract spatial class-activation heatmaps directly over webcam frames.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from backend.datasets.dataset_schema import CNN_IMAGE_SIZE, DatasetNotReadyError
from backend.models.base import (
    ModelNotTrainedError,
    build_standard_keras_callbacks,
    encode_labels,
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

GRADCAM_TARGET_LAYER = "gradcam_target_conv"


class CNNPostureClassifier:
    """Lightweight ConvNet for RGB frame posture classification & Grad-CAM explanations."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = model_dir or (TRAINED_MODELS_DIR / "cnn")
        self.model_path = self.model_dir / "cnn_model.keras"
        self.meta_path = self.model_dir / "cnn_metadata.json"

        self.model: tf.keras.Model | None = None
        self.image_size: tuple[int, int] = CNN_IMAGE_SIZE
        self.class_names: tuple[str, ...] = ACTIVITY_CLASSES

    @staticmethod
    def build_architecture(
        image_size: tuple[int, int] = CNN_IMAGE_SIZE,
        num_classes: int = len(ACTIVITY_CLASSES),
    ) -> tf.keras.Model:
        inputs = tf.keras.Input(shape=(image_size[1], image_size[0], 3), name="rgb_frame")
        x = tf.keras.layers.Conv2D(16, (3, 3), padding="same", activation="relu", name="conv_1")(inputs)
        x = tf.keras.layers.BatchNormalization(name="bn_1")(x)
        x = tf.keras.layers.MaxPooling2D((2, 2), name="pool_1")(x)

        x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv_2")(x)
        x = tf.keras.layers.BatchNormalization(name="bn_2")(x)
        x = tf.keras.layers.MaxPooling2D((2, 2), name="pool_2")(x)

        x = tf.keras.layers.Conv2D(
            64,
            (3, 3),
            padding="same",
            activation="relu",
            name=GRADCAM_TARGET_LAYER,
        )(x)
        x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
        x = tf.keras.layers.Dropout(0.30, name="drop_1")(x)
        x = tf.keras.layers.Dense(64, activation="relu", name="fc_1")(x)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="probabilities")(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="ergonomic_cnn_classifier")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def preprocess_bgr_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Resize BGR frame to (128, 128), convert to RGB, and scale to [0, 1]."""
        resized = cv2.resize(frame_bgr, self.image_size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return rgb

    def _load_images_from_split(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        valid_imgs: list[np.ndarray] = []
        valid_labels: list[str] = []

        for _, row in df.iterrows():
            img_path_str = str(row.get("image_path", "") or "").strip()
            if not img_path_str:
                continue
            p = Path(img_path_str)
            if not p.exists():
                continue
            img_bgr = cv2.imread(str(p))
            if img_bgr is None or img_bgr.size == 0:
                continue
            valid_imgs.append(self.preprocess_bgr_frame(img_bgr))
            valid_labels.append(str(row["label"]))

        if not valid_imgs:
            raise DatasetNotReadyError(
                "No valid frame images found in split `image_path` column for CNN training. "
                "Record custom webcam clips (or supply COCO images) before training CNN."
            )

        X = np.stack(valid_imgs, axis=0).astype(np.float32)
        y = encode_labels(pd.Series(valid_labels))
        return X, y

    def train_and_evaluate(
        self,
        splits_dir: Path = DATASET_SPLITS_DIR,
        outputs_dir: Path = OUTPUTS_DIR,
        epochs: int = 25,
        batch_size: int = 16,
        seed: int = 42,
    ) -> dict[str, Any]:
        set_deterministic_seeds(seed)
        df_train, df_val, df_test = load_static_feature_splits(splits_dir)

        X_train, y_train = self._load_images_from_split(df_train)
        try:
            X_val, y_val = self._load_images_from_split(df_val)
        except DatasetNotReadyError:
            X_val, y_val = X_train, y_train
        X_test, y_test = self._load_images_from_split(df_test)

        self.model = self.build_architecture(self.image_size, len(self.class_names))
        history = self.model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=min(batch_size, max(4, len(X_train))),
            callbacks=build_standard_keras_callbacks(monitor="val_loss"),
            verbose=0,
        )

        self.save(
            extra_meta={
                "epochs_trained": len(history.history.get("loss", [])),
                "train_images": int(len(X_train)),
                "val_images": int(len(X_val)),
                "gradcam_layer": GRADCAM_TARGET_LAYER,
            }
        )

        y_probs = self.model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_probs, axis=1)

        eval_result = evaluate_predictions(
            model_key="cnn",
            y_true=y_test,
            y_pred=y_pred,
            predict_fn=lambda: self.model.predict(X_test, verbose=0),
            n_samples_timed=len(X_test),
            artifact_size_bytes=self.model_path.stat().st_size,
            extra_metadata={"gradcam_layer": GRADCAM_TARGET_LAYER},
        )
        save_model_evaluation("cnn", eval_result, outputs_dir=outputs_dir)
        return eval_result

    def save(self, extra_meta: dict[str, Any] | None = None) -> None:
        if self.model is None:
            raise ModelNotTrainedError("Cannot save CNN model before training.")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model.save(self.model_path)
        meta = {
            "image_size": list(self.image_size),
            "class_names": list(self.class_names),
            "gradcam_layer": GRADCAM_TARGET_LAYER,
            **(extra_meta or {}),
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load(self) -> "CNNPostureClassifier":
        if not self.model_path.exists():
            raise ModelNotTrainedError(
                f"Trained CNN model not found in {self.model_dir}. Train the CNN model first."
            )
        self.model = tf.keras.models.load_model(self.model_path)
        return self

    def predict_one(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        if self.model is None:
            self.load()
        tensor = np.expand_dims(self.preprocess_bgr_frame(frame_bgr), axis=0)
        probs = self.model.predict(tensor, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        return {
            "model": "cnn",
            "predicted_class": self.class_names[pred_idx],
            "confidence": round(float(probs[pred_idx]), 4),
            "probabilities": {
                cls_name: round(float(probs[i]), 4)
                for i, cls_name in enumerate(self.class_names)
            },
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate CNN frame classifier")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    clf = CNNPostureClassifier()
    metrics = clf.train_and_evaluate(epochs=args.epochs, batch_size=args.batch_size)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
