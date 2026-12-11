"""
Unified Training & Model Comparison Orchestrator (Phases 4 & 5).

Runs static experiments (ANN, KNN, CNN) and/or temporal experiments (RNN, LSTM, GRU, Bi-LSTM)
on consistent train/val/test splits and prints a clean comparison summary.

Usage:
    python -m backend.models.train_all --experiment all
    python -m backend.models.train_all --experiment static
    python -m backend.models.train_all --experiment temporal
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from backend.datasets.dataset_schema import DatasetNotReadyError
from backend.models.ann.model import ANNPostureClassifier
from backend.models.bilstm.model import BiLSTMActivityClassifier
from backend.models.cnn.model import CNNPostureClassifier
from backend.models.evaluation import load_all_model_evaluations
from backend.models.gru.model import GRUActivityClassifier
from backend.models.knn.model import KNNLandmarkClassifier
from backend.models.lstm.model import LSTMActivityClassifier
from backend.models.rnn.model import RNNActivityClassifier
from backend.utils.config import DATASET_SPLITS_DIR, OUTPUTS_DIR, TRAINED_MODELS_DIR
from backend.utils.logger import get_logger

logger = get_logger(__name__)


def run_experiments(
    experiment: str = "all",
    splits_dir: Path = DATASET_SPLITS_DIR,
    models_root: Path = TRAINED_MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
    epochs_static: int = 40,
    epochs_temporal: int = 40,
) -> dict[str, Any]:
    """Train and evaluate selected model experiments without fabricating missing data."""
    results: dict[str, Any] = {}

    if experiment in ("all", "static"):
        for key, cls in (
            ("ann", ANNPostureClassifier),
            ("knn", KNNLandmarkClassifier),
            ("cnn", CNNPostureClassifier),
        ):
            try:
                instance = cls(model_dir=models_root / key)
                if key == "knn":
                    results[key] = instance.train_and_evaluate(
                        splits_dir=splits_dir,
                        outputs_dir=outputs_dir,
                    )
                else:
                    results[key] = instance.train_and_evaluate(
                        splits_dir=splits_dir,
                        outputs_dir=outputs_dir,
                        epochs=epochs_static if key == "ann" else min(25, epochs_static),
                    )
            except DatasetNotReadyError as exc:
                logger.warning("Skipping %s training: %s", key.upper(), exc)
                results[key] = {"model_key": key, "status": "Not evaluated", "reason": str(exc)}

    if experiment in ("all", "temporal"):
        for key, cls in (
            ("rnn", RNNActivityClassifier),
            ("lstm", LSTMActivityClassifier),
            ("gru", GRUActivityClassifier),
            ("bilstm", BiLSTMActivityClassifier),
        ):
            try:
                instance = cls(model_dir=models_root / key)
                results[key] = instance.train_and_evaluate(
                    splits_dir=splits_dir,
                    outputs_dir=outputs_dir,
                    epochs=epochs_temporal,
                )
            except DatasetNotReadyError as exc:
                logger.warning("Skipping %s training: %s", key.upper(), exc)
                results[key] = {"model_key": key, "status": "Not evaluated", "reason": str(exc)}

    return {
        "run_results": results,
        "comparison": load_all_model_evaluations(outputs_dir=outputs_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and compare static & temporal models")
    parser.add_argument("--experiment", choices=["all", "static", "temporal"], default="all")
    parser.add_argument("--epochs-static", type=int, default=40)
    parser.add_argument("--epochs-temporal", type=int, default=40)
    args = parser.parse_args()

    summary = run_experiments(
        experiment=args.experiment,
        epochs_static=args.epochs_static,
        epochs_temporal=args.epochs_temporal,
    )
    print("\n=== MODEL COMPARISON SUMMARY ===")
    for key, entry in summary["comparison"].items():
        if entry["status"] == "Evaluated":
            print(
                f"{entry['display_name']:<20} | Exp: {entry['experiment']:<8} | "
                f"Acc: {entry['accuracy']:.4f} | F1: {entry['f1_score']:.4f} | "
                f"Inf: {entry['inference_time_ms']} ms"
            )
        else:
            print(f"{entry['display_name']:<20} | Exp: {entry['experiment']:<8} | Status: Not evaluated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
