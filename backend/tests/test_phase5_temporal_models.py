"""Unit and integration tests for Phase 5 Temporal Models (RNN, LSTM, GRU, Bi-LSTM)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.datasets.dataset_schema import DatasetNotReadyError
from backend.features.posture_features import POSTURE_FEATURE_NAMES
from backend.models.base import ModelNotTrainedError
from backend.models.bilstm.model import BiLSTMActivityClassifier
from backend.models.evaluation import load_all_model_evaluations
from backend.models.gru.model import GRUActivityClassifier
from backend.models.lstm.model import LSTMActivityClassifier
from backend.models.rnn.model import RNNActivityClassifier
from backend.models.train_all import run_experiments
from backend.utils.config import ACTIVITY_CLASSES


def _build_temporal_test_splits(tmp_path: Path) -> tuple[Path, Path, Path]:
    splits_dir = tmp_path / "splits"
    outputs_dir = tmp_path / "outputs"
    models_dir = tmp_path / "models"
    splits_dir.mkdir(parents=True)

    seq_len = 12
    n_feat = len(POSTURE_FEATURE_NAMES)

    def make_seq(per_class: int):
        xs, ys = [], []
        for c_idx in range(len(ACTIVITY_CLASSES)):
            for i in range(per_class):
                t = np.linspace(0.0, 1.0, seq_len)[:, None]
                seq = np.full((seq_len, n_feat), float(c_idx), dtype=np.float32) + (0.05 * t) + (0.01 * i)
                xs.append(seq)
                ys.append(c_idx)
        return np.stack(xs, axis=0).astype(np.float32), np.array(ys, dtype=np.int64)

    X_train, y_train = make_seq(4)
    X_val, y_val = make_seq(2)
    X_test, y_test = make_seq(2)

    np.savez_compressed(
        splits_dir / "temporal_splits.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )
    return splits_dir, outputs_dir, models_dir


def test_temporal_models_missing_data_guard(tmp_path: Path) -> None:
    lstm = LSTMActivityClassifier(model_dir=tmp_path / "lstm")
    with pytest.raises(ModelNotTrainedError):
        lstm.load()
    with pytest.raises(DatasetNotReadyError):
        lstm.train_and_evaluate(splits_dir=tmp_path / "missing", outputs_dir=tmp_path / "out")


def test_rnn_lstm_gru_bilstm_train_and_compare(tmp_path: Path) -> None:
    splits_dir, outputs_dir, models_dir = _build_temporal_test_splits(tmp_path)
    summary = run_experiments(
        experiment="temporal",
        splits_dir=splits_dir,
        models_root=models_dir,
        outputs_dir=outputs_dir,
        epochs_temporal=2,
    )

    for key, cls in (
        ("rnn", RNNActivityClassifier),
        ("lstm", LSTMActivityClassifier),
        ("gru", GRUActivityClassifier),
        ("bilstm", BiLSTMActivityClassifier),
    ):
        assert summary["comparison"][key]["status"] == "Evaluated"
        assert summary["comparison"][key]["test_samples"] == 12
        reloaded = cls(model_dir=models_dir / key).load()
        pred = reloaded.predict_sequence(np.zeros((12, len(POSTURE_FEATURE_NAMES)), dtype=np.float32))
        assert pred["predicted_class"] in ACTIVITY_CLASSES

    evals = load_all_model_evaluations(outputs_dir=outputs_dir)
    assert evals["ann"]["status"] == "Not evaluated"
    assert evals["bilstm"]["status"] == "Evaluated"
