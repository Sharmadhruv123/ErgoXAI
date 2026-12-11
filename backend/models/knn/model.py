"""
Model B: K-Nearest Neighbors (KNN) for Static Landmark Classification.

Input: Translation- and scale-normalized 33-point MediaPipe landmarks (132 dims).
Includes automated hyperparameter tuning for K (`n_neighbors`) and distance weighting.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.models.base import (
    ModelNotTrainedError,
    encode_labels,
    extract_landmark_feature_matrix,
    load_static_feature_splits,
    normalize_landmark_matrix,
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


class KNNLandmarkClassifier:
    """Trainable and K-tuned KNN classifier operating on normalized body landmarks."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = model_dir or (TRAINED_MODELS_DIR / "knn")
        self.pipeline_path = self.model_dir / "knn_pipeline.joblib"
        self.meta_path = self.model_dir / "knn_metadata.json"

        self.pipeline: Pipeline | None = None
        self.class_names: tuple[str, ...] = ACTIVITY_CLASSES

    def train_and_evaluate(
        self,
        splits_dir: Path = DATASET_SPLITS_DIR,
        outputs_dir: Path = OUTPUTS_DIR,
        candidate_k: tuple[int, ...] = (1, 3, 5, 7, 9, 11, 15),
    ) -> dict[str, Any]:
        """Tune K on the validation split, refit best KNN on train, and evaluate on test."""
        df_train, df_val, df_test = load_static_feature_splits(splits_dir)

        X_train = extract_landmark_feature_matrix(df_train)
        y_train = encode_labels(df_train["label"])
        X_val = extract_landmark_feature_matrix(df_val) if not df_val.empty else X_train
        y_val = encode_labels(df_val["label"]) if not df_val.empty else y_train
        X_test = extract_landmark_feature_matrix(df_test)
        y_test = encode_labels(df_test["label"])

        valid_ks = [k for k in candidate_k if k <= len(X_train)]
        if not valid_ks:
            valid_ks = [max(1, len(X_train))]

        best_score = -1.0
        best_params: dict[str, Any] = {"n_neighbors": valid_ks[0], "weights": "distance"}
        tuning_history: list[dict[str, Any]] = []

        for k in valid_ks:
            for weight_mode in ("uniform", "distance"):
                pipe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("knn", KNeighborsClassifier(n_neighbors=k, weights=weight_mode, metric="euclidean")),
                    ]
                )
                pipe.fit(X_train, y_train)
                val_pred = pipe.predict(X_val)
                val_acc = float(accuracy_score(y_val, val_pred))
                tuning_history.append(
                    {"k": k, "weights": weight_mode, "val_accuracy": round(val_acc, 4)}
                )
                if val_acc > best_score:
                    best_score = val_acc
                    best_params = {"n_neighbors": k, "weights": weight_mode}

        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "knn",
                    KNeighborsClassifier(
                        n_neighbors=best_params["n_neighbors"],
                        weights=best_params["weights"],
                        metric="euclidean",
                    ),
                ),
            ]
        )
        self.pipeline.fit(X_train, y_train)

        self.save(
            extra_meta={
                "best_k": best_params["n_neighbors"],
                "best_weights": best_params["weights"],
                "best_val_accuracy": round(best_score, 4),
                "k_tuning_curve": tuning_history,
                "train_samples": int(len(X_train)),
            }
        )

        # Save small background matrix for SHAP/LIME if needed
        np.save(self.model_dir / "knn_background_landmarks.npy", X_train[: min(80, len(X_train))])

        y_pred = self.pipeline.predict(X_test)
        eval_result = evaluate_predictions(
            model_key="knn",
            y_true=y_test,
            y_pred=y_pred,
            predict_fn=lambda: self.pipeline.predict(X_test),
            n_samples_timed=len(X_test),
            artifact_size_bytes=self.pipeline_path.stat().st_size,
            extra_metadata={
                "best_k": best_params["n_neighbors"],
                "best_weights": best_params["weights"],
                "k_tuning_curve": tuning_history,
            },
        )
        save_model_evaluation("knn", eval_result, outputs_dir=outputs_dir)
        return eval_result

    def save(self, extra_meta: dict[str, Any] | None = None) -> None:
        if self.pipeline is None:
            raise ModelNotTrainedError("Cannot save KNN model before training.")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, self.pipeline_path)
        meta = {"class_names": list(self.class_names), **(extra_meta or {})}
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load(self) -> "KNNLandmarkClassifier":
        if not self.pipeline_path.exists():
            raise ModelNotTrainedError(
                f"Trained KNN model not found in {self.model_dir}. Train the KNN model first."
            )
        self.pipeline = joblib.load(self.pipeline_path)
        return self

    def predict_proba(self, raw_landmarks: np.ndarray) -> np.ndarray:
        """Predict class probabilities from raw or normalized 132-dim landmark vectors."""
        if self.pipeline is None:
            self.load()
        arr = np.atleast_2d(np.asarray(raw_landmarks, dtype=np.float32))
        norm = normalize_landmark_matrix(arr)
        probs = self.pipeline.predict_proba(norm)
        # Ensure shape is always (N, 6) even if a training split lacked a class
        knn_classes = list(self.pipeline.named_steps["knn"].classes_)
        if len(knn_classes) == len(self.class_names):
            return probs
        full_probs = np.zeros((len(arr), len(self.class_names)), dtype=np.float32)
        for col_i, cls_idx in enumerate(knn_classes):
            full_probs[:, int(cls_idx)] = probs[:, col_i]
        return full_probs

    def predict_one(self, flat_landmarks: np.ndarray) -> dict[str, Any]:
        probs = self.predict_proba(flat_landmarks.reshape(1, -1))[0]
        pred_idx = int(np.argmax(probs))
        return {
            "model": "knn",
            "predicted_class": self.class_names[pred_idx],
            "confidence": round(float(probs[pred_idx]), 4),
            "probabilities": {
                cls_name: round(float(probs[i]), 4)
                for i, cls_name in enumerate(self.class_names)
            },
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and tune KNN landmark classifier")
    parser.add_argument("--k-values", nargs="+", type=int, default=[1, 3, 5, 7, 9, 11, 15])
    args = parser.parse_args()

    clf = KNNLandmarkClassifier()
    metrics = clf.train_and_evaluate(candidate_k=tuple(args.k_values))
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
