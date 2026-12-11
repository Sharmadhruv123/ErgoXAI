"""
Shared Model Evaluation & Metrics Registry (Phases 4 & 5).

Computes real test-set metrics (accuracy, precision, recall, F1-score, confusion matrix,
per-sample inference latency, FPS throughput, and memory footprint) and persists results
to `outputs/evaluation_results.json`.

Never fabricates metrics: any model without an evaluation entry is explicitly reported
as "Not evaluated".
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psutil
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from backend.utils.config import ACTIVITY_CLASSES, OUTPUTS_DIR
from backend.utils.logger import get_logger

logger = get_logger(__name__)

ALL_MODEL_KEYS: tuple[str, ...] = (
    "ann",
    "knn",
    "cnn",
    "rnn",
    "lstm",
    "gru",
    "bilstm",
)

MODEL_DISPLAY_METADATA: dict[str, dict[str, str]] = {
    "ann": {"name": "ANN (MLP)", "experiment": "static", "input_type": "26 Posture Features"},
    "knn": {"name": "KNN (Tuned K)", "experiment": "static", "input_type": "Normalized 33 Landmarks"},
    "cnn": {"name": "CNN (ConvNet)", "experiment": "static", "input_type": "128x128 RGB Frames"},
    "rnn": {"name": "SimpleRNN", "experiment": "temporal", "input_type": "30-Frame Feature Sequences"},
    "lstm": {"name": "LSTM", "experiment": "temporal", "input_type": "30-Frame Feature Sequences"},
    "gru": {"name": "GRU", "experiment": "temporal", "input_type": "30-Frame Feature Sequences"},
    "bilstm": {"name": "Bi-LSTM", "experiment": "temporal", "input_type": "30-Frame Feature Sequences"},
}


def get_evaluation_file(outputs_dir: Path = OUTPUTS_DIR) -> Path:
    return outputs_dir / "evaluation_results.json"


def evaluate_predictions(
    model_key: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    predict_fn: Callable[[], Any] | None = None,
    n_samples_timed: int = 0,
    artifact_size_bytes: int = 0,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Compute full classification & runtime metrics on real test predictions.
    """
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty arrays of equal length.")

    labels_idx = list(range(len(ACTIVITY_CLASSES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    prec_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cls_report = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=list(ACTIVITY_CLASSES),
        output_dict=True,
        zero_division=0,
    )

    inference_ms = None
    fps_capacity = None
    if predict_fn is not None and n_samples_timed > 0:
        t0 = time.perf_counter()
        predict_fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        inference_ms = round(elapsed_ms / n_samples_timed, 4)
        if inference_ms > 0:
            fps_capacity = round(1000.0 / inference_ms, 2)

    process_mem_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)

    result: dict[str, Any] = {
        "model_key": model_key,
        "display_name": MODEL_DISPLAY_METADATA.get(model_key, {}).get("name", model_key.upper()),
        "experiment": MODEL_DISPLAY_METADATA.get(model_key, {}).get("experiment", "unknown"),
        "input_type": MODEL_DISPLAY_METADATA.get(model_key, {}).get("input_type", ""),
        "status": "Evaluated",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "test_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "precision": round(prec_macro, 4),
        "recall": round(rec_macro, 4),
        "f1_score": round(f1_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "inference_time_ms": inference_ms,
        "fps_capacity": fps_capacity,
        "memory_usage_mb": process_mem_mb,
        "artifact_size_kb": round(artifact_size_bytes / 1024.0, 2) if artifact_size_bytes else 0.0,
        "confusion_matrix": cm.tolist(),
        "class_labels": list(ACTIVITY_CLASSES),
        "per_class_metrics": {
            cls_name: {
                "precision": round(float(cls_report[cls_name]["precision"]), 4),
                "recall": round(float(cls_report[cls_name]["recall"]), 4),
                "f1_score": round(float(cls_report[cls_name]["f1-score"]), 4),
                "support": int(cls_report[cls_name]["support"]),
            }
            for cls_name in ACTIVITY_CLASSES
            if cls_name in cls_report
        },
        "extra": extra_metadata or {},
    }
    return result


def save_model_evaluation(
    model_key: str,
    evaluation_payload: dict[str, Any],
    outputs_dir: Path = OUTPUTS_DIR,
) -> Path:
    """Persist or update a single model's evaluation metrics in `evaluation_results.json`."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    eval_file = get_evaluation_file(outputs_dir)

    data: dict[str, Any] = {}
    if eval_file.exists():
        try:
            data = json.loads(eval_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}

    data[model_key] = evaluation_payload
    eval_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info(
        "Saved evaluation for %s -> accuracy=%.4f, f1=%.4f (%s)",
        model_key,
        evaluation_payload.get("accuracy", 0.0),
        evaluation_payload.get("f1_score", 0.0),
        eval_file,
    )
    return eval_file


def load_all_model_evaluations(outputs_dir: Path = OUTPUTS_DIR) -> dict[str, dict[str, Any]]:
    """
    Return evaluation status for all 7 models.
    Any model without real evaluation data returns status='Not evaluated'.
    """
    eval_file = get_evaluation_file(outputs_dir)
    stored: dict[str, Any] = {}
    if eval_file.exists():
        try:
            stored = json.loads(eval_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            stored = {}

    summary: dict[str, dict[str, Any]] = {}
    for key in ALL_MODEL_KEYS:
        if key in stored and isinstance(stored[key], dict):
            summary[key] = stored[key]
        else:
            meta = MODEL_DISPLAY_METADATA[key]
            summary[key] = {
                "model_key": key,
                "display_name": meta["name"],
                "experiment": meta["experiment"],
                "input_type": meta["input_type"],
                "status": "Not evaluated",
                "evaluated_at": None,
                "test_samples": 0,
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "inference_time_ms": None,
                "fps_capacity": None,
                "memory_usage_mb": None,
                "confusion_matrix": None,
                "class_labels": list(ACTIVITY_CLASSES),
            }
    return summary
