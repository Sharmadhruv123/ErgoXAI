"""
Real-Time Webcam Monitoring, Multi-Model Inference, and Session History Service (Phase 7).

Coordinates:
- OpenCV Webcam + MediaPipe 33-Point Pose Landmarker
- Real-time 26 Posture Feature Extraction
- Real Model Inference (ANN, KNN, CNN, RNN, LSTM, GRU, Bi-LSTM) when trained models exist
  (returns explicit `prediction_available: False` instead of fake predictions when untrained)
- Sustained Posture Alert Engine
- MySQL persistence & MJPEG frame streaming
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

import cv2
import numpy as np

from backend.camera.pose_landmarker import MediaPipePoseLandmarker
from backend.camera.webcam_stream import CameraError, FPSCounter, WebcamStream
from backend.database.mysql_manager import MySQLManager
from backend.explainability.xai_service import ExplainabilityService
from backend.features.posture_features import PostureFeatureExtractor
from backend.models.ann.model import ANNPostureClassifier
from backend.models.base import ModelNotTrainedError
from backend.models.bilstm.model import BiLSTMActivityClassifier
from backend.models.cnn.model import CNNPostureClassifier
from backend.models.gru.model import GRUActivityClassifier
from backend.models.knn.model import KNNLandmarkClassifier
from backend.models.lstm.model import LSTMActivityClassifier
from backend.models.rnn.model import RNNActivityClassifier
from backend.services.alert_engine import PostureAlertEngine
from backend.utils.config import (
    ACTIVITY_CLASSES,
    CLASS_DISPLAY_NAMES,
    CameraConfig,
    DATASET_SPLITS_DIR,
    POSTURE_RISK_LEVELS,
    TRAINED_MODELS_DIR,
)
from backend.utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_MODELS = ("ann", "knn", "cnn", "rnn", "lstm", "gru", "bilstm")
TEMPORAL_MODELS = frozenset({"rnn", "lstm", "gru", "bilstm"})


class MonitoringService:
    """Singleton-style coordinator for live webcam monitoring and AI inference."""

    def __init__(
        self,
        models_root: Path = TRAINED_MODELS_DIR,
        splits_dir: Path = DATASET_SPLITS_DIR,
        db_manager: MySQLManager | None = None,
        socketio: Any | None = None,
    ) -> None:
        self.models_root = models_root
        self.splits_dir = splits_dir
        self.db = db_manager or MySQLManager()
        self.socketio = socketio

        self.camera_config = CameraConfig()
        self.alert_engine = PostureAlertEngine()
        self.xai_service = ExplainabilityService(models_root=models_root, splits_dir=splits_dir)

        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._running = False
        self._active_model_key = "ann"
        self._session_id = uuid.uuid4().hex[:10]

        self._latest_jpeg: bytes | None = None
        self._latest_raw_frame: np.ndarray | None = None
        self._latest_feature_vec: np.ndarray | None = None
        self._latest_landmarks_vec: np.ndarray | None = None
        self._latest_state: dict[str, Any] = self._build_idle_state()

        # In-session ring buffers for live charts & fallback when MySQL is offline
        self._detection_history: deque[dict[str, Any]] = deque(maxlen=300)
        self._posture_history: deque[dict[str, Any]] = deque(maxlen=300)
        self._class_counts: dict[str, int] = {c: 0 for c in ACTIVITY_CLASSES}
        self._total_detections = 0

        # Sequence buffer for temporal models (T = 30 frames)
        self._sequence_buffer: deque[np.ndarray] = deque(maxlen=30)

        # Lazy-loaded model cache
        self._loaded_models: dict[str, Any] = {}

    def _build_idle_state(self) -> dict[str, Any]:
        return {
            "camera_running": False,
            "error": None,
            "fps": 0.0,
            "inference_time_ms": 0.0,
            "pose_detected": False,
            "landmark_count": 0,
            "landmarks": [],
            "measurements": None,
            "active_model": self._active_model_key,
            "prediction_available": False,
            "predicted_class": None,
            "display_name": None,
            "confidence": None,
            "probabilities": {},
            "risk_level": "unknown",
            "prediction_message": "Camera is stopped.",
            "alert_status": {
                "smoothed_class": None,
                "active_risk": False,
                "active_risk_label": None,
                "current_risk_duration_s": 0.0,
                "new_alert": None,
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def get_model_availability(self) -> dict[str, bool]:
        """Check which of the 7 models have saved weights on disk."""
        expected_files = {
            "ann": self.models_root / "ann" / "ann_model.keras",
            "knn": self.models_root / "knn" / "knn_pipeline.joblib",
            "cnn": self.models_root / "cnn" / "cnn_model.keras",
            "rnn": self.models_root / "rnn" / "rnn_model.keras",
            "lstm": self.models_root / "lstm" / "lstm_model.keras",
            "gru": self.models_root / "gru" / "gru_model.keras",
            "bilstm": self.models_root / "bilstm" / "bilstm_model.keras",
        }
        return {k: path.exists() for k, path in expected_files.items()}

    def _get_or_load_model(self, model_key: str) -> Any:
        key = model_key.lower()
        if key not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model '{model_key}'. Choose from {SUPPORTED_MODELS}")

        if key in self._loaded_models:
            return self._loaded_models[key]

        cls_map = {
            "ann": ANNPostureClassifier,
            "knn": KNNLandmarkClassifier,
            "cnn": CNNPostureClassifier,
            "rnn": RNNActivityClassifier,
            "lstm": LSTMActivityClassifier,
            "gru": GRUActivityClassifier,
            "bilstm": BiLSTMActivityClassifier,
        }
        instance = cls_map[key](model_dir=self.models_root / key).load()
        self._loaded_models[key] = instance
        return instance

    def invalidate_model_cache(self) -> None:
        with self._lock:
            self._loaded_models.clear()
            self.xai_service = ExplainabilityService(
                models_root=self.models_root,
                splits_dir=self.splits_dir,
            )

    def set_active_model(self, model_key: str) -> str:
        key = model_key.lower()
        if key not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model '{model_key}'.")
        with self._lock:
            self._active_model_key = key
        return key

    def start_monitoring(self, camera_index: int | None = None, model_key: str | None = None) -> dict[str, Any]:
        with self._lock:
            if model_key:
                self._active_model_key = model_key.lower()
            if self._running:
                return {"started": True, "already_running": True, "camera_index": self.camera_config.camera_index}

            if camera_index is not None:
                self.camera_config = CameraConfig(
                    camera_index=int(camera_index),
                    width=self.camera_config.width,
                    height=self.camera_config.height,
                    fps=self.camera_config.fps,
                    pose_model_variant=self.camera_config.pose_model_variant,
                )

            self._stop_event.clear()
            self._session_id = uuid.uuid4().hex[:10]
            self._sequence_buffer.clear()

            # Test-open webcam synchronously so camera errors surface immediately via REST API
            webcam = WebcamStream(self.camera_config)
            webcam.start()

            self._running = True
            self._thread = threading.Thread(
                target=self._capture_loop,
                args=(webcam,),
                daemon=True,
                name="webcam-pose-loop",
            )
            self._thread.start()
            return {
                "started": True,
                "already_running": False,
                "camera_index": self.camera_config.camera_index,
                "active_model": self._active_model_key,
            }

    def stop_monitoring(self) -> dict[str, Any]:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        with self._lock:
            self._running = False
            self._thread = None
            self._latest_state["camera_running"] = False
            self._latest_state["prediction_message"] = "Camera stopped by user."
        return {"stopped": True}

    def _capture_loop(self, webcam: WebcamStream) -> None:
        landmarker = MediaPipePoseLandmarker(config=self.camera_config, running_mode="VIDEO")
        extractor = PostureFeatureExtractor()
        fps_counter = FPSCounter(window_size=25)
        frame_count = 0
        last_db_log_ts = 0.0

        try:
            while not self._stop_event.is_set():
                try:
                    frame = webcam.read_frame()
                except CameraError as exc:
                    with self._lock:
                        self._latest_state["camera_running"] = False
                        self._latest_state["error"] = str(exc)
                    break

                frame = cv2.flip(frame, 1)
                pose_res = landmarker.detect(frame)
                annotated = landmarker.draw_skeleton(frame, pose_res)
                fps = fps_counter.tick()
                frame_count += 1

                measurements_dict: dict[str, float] | None = None
                feature_vec: np.ndarray | None = None
                landmarks_vec: np.ndarray | None = None

                pred_payload: dict[str, Any] = {
                    "prediction_available": False,
                    "predicted_class": None,
                    "display_name": None,
                    "confidence": None,
                    "probabilities": {},
                    "risk_level": "unknown",
                    "prediction_message": "Waiting for body detection...",
                }

                if pose_res.detected:
                    meas = extractor.extract_from_pose_result(pose_res)
                    if meas is not None:
                        measurements_dict = meas.to_dict()
                        feature_vec = meas.to_vector()
                        landmarks_vec = pose_res.to_flat_vector()
                        self._sequence_buffer.append(feature_vec)
                        pred_payload = self._run_live_prediction(
                            model_key=self._active_model_key,
                            feature_vec=feature_vec,
                            landmarks_vec=landmarks_vec,
                            frame_bgr=frame,
                        )
                else:
                    extractor.reset()
                    self._sequence_buffer.clear()

                alert_status = self.alert_engine.process_prediction(
                    predicted_class=pred_payload["predicted_class"],
                    confidence=pred_payload["confidence"],
                    model_used=self._active_model_key,
                )

                # Draw clean status banner on live stream frame
                self._overlay_live_banner(annotated, fps, pose_res.detected, pred_payload, alert_status)
                ok, jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                jpg_bytes = jpg.tobytes() if ok else None

                now_iso = datetime.now(timezone.utc).isoformat()
                state = {
                    "camera_running": True,
                    "error": None,
                    "fps": round(fps, 1),
                    "inference_time_ms": round(pose_res.inference_time_ms, 2),
                    "pose_detected": pose_res.detected,
                    "landmark_count": len(pose_res.landmarks),
                    "landmarks": [lm.to_dict() for lm in pose_res.landmarks],
                    "measurements": measurements_dict,
                    "active_model": self._active_model_key,
                    **pred_payload,
                    "alert_status": alert_status,
                    "timestamp": now_iso,
                }

                with self._lock:
                    if jpg_bytes is not None:
                        self._latest_jpeg = jpg_bytes
                    self._latest_raw_frame = frame
                    self._latest_feature_vec = feature_vec
                    self._latest_landmarks_vec = landmarks_vec
                    self._latest_state = state

                    if pose_res.detected:
                        self._total_detections += 1
                        if pred_payload["predicted_class"] in self._class_counts:
                            self._class_counts[pred_payload["predicted_class"]] += 1

                    # Record posture history at ~2 Hz to keep memory compact
                    if frame_count % 15 == 0 and measurements_dict is not None:
                        hist_entry = {
                            "timestamp": now_iso,
                            "predicted_class": pred_payload["predicted_class"],
                            "confidence": pred_payload["confidence"],
                            "risk_level": pred_payload["risk_level"],
                            "fps": round(fps, 1),
                            **measurements_dict,
                        }
                        self._posture_history.appendleft(hist_entry)
                        self._detection_history.appendleft(
                            {
                                "timestamp": now_iso,
                                "pose_detected": True,
                                "predicted_class": pred_payload["predicted_class"],
                                "confidence": pred_payload["confidence"],
                                "model_used": self._active_model_key,
                                "risk_level": pred_payload["risk_level"],
                                "fps": round(fps, 1),
                            }
                        )

                # Persist to MySQL every ~1 second and immediately on alerts
                now_mono = time.monotonic()
                if alert_status.get("new_alert"):
                    na = alert_status["new_alert"]
                    self.db.log_alert(
                        posture_label=na["posture_label"],
                        severity=na["severity"],
                        duration_seconds=na["duration_seconds"],
                        confidence=na["confidence"],
                        model_used=na["model_used"],
                        message=na["message"],
                    )
                    if self.socketio is not None:
                        self.socketio.emit("alert_triggered", na)

                if (now_mono - last_db_log_ts) >= 1.0 and pose_res.detected:
                    last_db_log_ts = now_mono
                    self.db.log_detection_bundle(
                        session_id=self._session_id,
                        pose_detected=pose_res.detected,
                        fps=fps,
                        inference_time_ms=pose_res.inference_time_ms,
                        predicted_class=pred_payload["predicted_class"],
                        confidence=pred_payload["confidence"],
                        model_used=self._active_model_key if pred_payload["prediction_available"] else None,
                        risk_level=pred_payload["risk_level"],
                        measurements=measurements_dict,
                        probabilities=pred_payload["probabilities"],
                        experiment_type="temporal" if self._active_model_key in TEMPORAL_MODELS else "static",
                    )

                if self.socketio is not None and frame_count % 3 == 0:
                    # Emit compact update without full 33-landmark array every tick unless needed
                    compact = dict(state)
                    self.socketio.emit("live_update", compact)
        finally:
            webcam.stop()
            landmarker.close()
            with self._lock:
                self._running = False

    def _run_live_prediction(
        self,
        model_key: str,
        feature_vec: np.ndarray,
        landmarks_vec: np.ndarray,
        frame_bgr: np.ndarray,
    ) -> dict[str, Any]:
        try:
            model = self._get_or_load_model(model_key)
        except ModelNotTrainedError:
            return {
                "prediction_available": False,
                "predicted_class": None,
                "display_name": None,
                "confidence": None,
                "probabilities": {},
                "risk_level": "unknown",
                "prediction_message": (
                    f"Model '{model_key.upper()}' is not trained yet. "
                    "Pose landmarks and measurements are active; record data and train models to enable predictions."
                ),
            }

        if model_key in TEMPORAL_MODELS:
            req_len = getattr(model, "sequence_length", 30)
            if len(self._sequence_buffer) < req_len:
                return {
                    "prediction_available": False,
                    "predicted_class": None,
                    "display_name": None,
                    "confidence": None,
                    "probabilities": {},
                    "risk_level": "unknown",
                    "prediction_message": (
                        f"Buffering sequence frames ({len(self._sequence_buffer)}/{req_len}) for {model_key.upper()}..."
                    ),
                }
            seq = np.stack(list(self._sequence_buffer)[-req_len:], axis=0)
            res = model.predict_sequence(seq)
        elif model_key == "ann":
            res = model.predict_one(feature_vec)
        elif model_key == "knn":
            res = model.predict_one(landmarks_vec)
        else:
            res = model.predict_one(frame_bgr)

        cls_name = res["predicted_class"]
        return {
            "prediction_available": True,
            "predicted_class": cls_name,
            "display_name": CLASS_DISPLAY_NAMES.get(cls_name, cls_name),
            "confidence": res["confidence"],
            "probabilities": res["probabilities"],
            "risk_level": POSTURE_RISK_LEVELS.get(cls_name, "unknown"),
            "prediction_message": f"{model_key.upper()} active",
        }

    def predict_with_model(
        self,
        model_key: str,
        feature_vector: np.ndarray | None = None,
        landmarks_vector: np.ndarray | None = None,
        sequence_matrix: np.ndarray | None = None,
        frame_bgr: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Run explicit single-shot prediction using a specified trained model."""
        key = model_key.lower()
        model = self._get_or_load_model(key)

        if key == "ann":
            vec = feature_vector if feature_vector is not None else self._latest_feature_vec
            if vec is None:
                raise ValueError("No 26-feature posture vector provided or available from live stream.")
            return model.predict_one(np.asarray(vec, dtype=np.float32))
        if key == "knn":
            vec = landmarks_vector if landmarks_vector is not None else self._latest_landmarks_vec
            if vec is None:
                raise ValueError("No 132-dim landmark vector provided or available from live stream.")
            return model.predict_one(np.asarray(vec, dtype=np.float32))
        if key == "cnn":
            frm = frame_bgr if frame_bgr is not None else self._latest_raw_frame
            if frm is None:
                raise ValueError("No BGR image frame provided or available from live stream.")
            return model.predict_one(frm)
        if key in TEMPORAL_MODELS:
            if sequence_matrix is not None:
                seq = np.asarray(sequence_matrix, dtype=np.float32)
            elif len(self._sequence_buffer) >= getattr(model, "sequence_length", 30):
                req_len = getattr(model, "sequence_length", 30)
                seq = np.stack(list(self._sequence_buffer)[-req_len:], axis=0)
            else:
                raise ValueError("Insufficient sequence frames for temporal model prediction.")
            return model.predict_sequence(seq)

        raise ValueError(f"Unsupported model key: {model_key}")

    def explain_latest(self, include: tuple[str, ...] = ("lime", "shap", "gradcam")) -> dict[str, Any]:
        with self._lock:
            feat = self._latest_feature_vec.copy() if self._latest_feature_vec is not None else None
            frm = self._latest_raw_frame.copy() if self._latest_raw_frame is not None else None
        return self.xai_service.explain_all(feature_vector=feat, frame_bgr=frm, include=include)

    def mjpeg_frame_generator(self) -> Generator[bytes, None, None]:
        """Yield multipart MJPEG frames for the Live Monitoring video stream."""
        placeholder = self._render_placeholder_jpeg("Camera standby - Click Start Monitoring")
        while True:
            with self._lock:
                running = self._running
                jpg = self._latest_jpeg
            frame_bytes = jpg if (running and jpg is not None) else placeholder
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
            time.sleep(0.033)

    @staticmethod
    def _render_placeholder_jpeg(message: str) -> bytes:
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        canvas[:, :] = (24, 32, 48)
        cv2.putText(canvas, message, (70, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 205, 240), 2, cv2.LINE_AA)
        _, buf = cv2.imencode(".jpg", canvas)
        return buf.tobytes()

    @staticmethod
    def _overlay_live_banner(
        frame: np.ndarray,
        fps: float,
        detected: bool,
        pred: dict[str, Any],
        alert_status: dict[str, Any],
    ) -> None:
        cv2.rectangle(frame, (10, 10), (390, 96), (18, 26, 40), -1)
        cv2.rectangle(frame, (10, 10), (390, 96), (220, 140, 40), 1)
        cv2.putText(
            frame,
            f"FPS: {fps:.1f} | Pose: {'33 pts' if detected else 'None'}",
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        act_text = (
            f"{pred['display_name']} ({pred['confidence']*100:.0f}%)"
            if pred["prediction_available"]
            else "Model not trained / buffering"
        )
        color = (80, 120, 255) if pred["risk_level"] == "high" else (90, 225, 130)
        cv2.putText(frame, act_text, (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

        if alert_status.get("active_risk"):
            dur = alert_status.get("current_risk_duration_s", 0.0)
            cv2.putText(
                frame,
                f"Risk posture hold: {dur:.1f}s",
                (20, 84),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (70, 165, 255),
                1,
                cv2.LINE_AA,
            )

    def get_latest_state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest_state)

    def get_dashboard_stats(self) -> dict[str, Any]:
        with self._lock:
            latest = dict(self._latest_state)
            total = self._total_detections
            counts = dict(self._class_counts)
            recent_dets = list(self._detection_history)[:20]

        alerts = self.db.fetch_recent_alerts(limit=10)
        if alerts is None:
            alerts = self.alert_engine.get_history(limit=10)

        return {
            "total_detections": total,
            "current_activity": latest.get("display_name") or "No active detection",
            "current_class": latest.get("predicted_class"),
            "current_confidence": latest.get("confidence"),
            "current_risk_level": latest.get("risk_level"),
            "camera_running": latest.get("camera_running", False),
            "fps": latest.get("fps", 0.0),
            "active_model": latest.get("active_model", "ann"),
            "posture_statistics": counts,
            "recent_warnings": alerts,
            "recent_detections": recent_dets,
            "model_availability": self.get_model_availability(),
        }

    def get_posture_history(self, limit: int = 100) -> list[dict[str, Any]]:
        db_rows = self.db.fetch_recent_detections(limit=limit)
        if db_rows is not None and len(db_rows) > 0:
            return db_rows
        with self._lock:
            return list(self._posture_history)[:limit]
