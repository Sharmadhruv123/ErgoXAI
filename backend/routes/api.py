"""
Flask REST API Blueprint (Phase 7 & Phase 8).

Exposes endpoints for:
- Webcam start/stop/status and live MJPEG stream
- Live posture detection results & posture history
- Feature extraction, single-shot model inference, and XAI (LIME, SHAP, Grad-CAM)
- Dashboard statistics, model comparison, model training, dataset management, alerts, and reports
"""

from __future__ import annotations

import base64
import threading
from typing import Any

import cv2
import numpy as np
from flask import Blueprint, Response, current_app, jsonify, request

from backend.camera.webcam_stream import CameraError
from backend.datasets.collector import CustomDatasetCollector
from backend.datasets.dataset_schema import DatasetNotReadyError, get_master_features_csv
from backend.datasets.preprocessor import get_dataset_statistics, prepare_all_splits
from backend.explainability.lime_explainer import IncompatibleExplainerError
from backend.features.posture_features import PostureFeatureExtractor
from backend.models.base import ModelNotTrainedError
from backend.models.evaluation import load_all_model_evaluations
from backend.models.train_all import run_experiments
from backend.services.reporting_service import (
    build_comprehensive_report,
    export_report_csv,
    export_report_markdown,
)
from backend.utils.config import ACTIVITY_CLASSES

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _monitoring():
    return current_app.config["MONITORING_SERVICE"]


def _decode_base64_bgr(data_url: str) -> np.ndarray:
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(encoded)
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Invalid base64 image frame.")
    return frame


@api_bp.get("/health")
def health_check():
    mon = _monitoring()
    return jsonify(
        {
            "status": "ok",
            "camera_running": mon.get_latest_state()["camera_running"],
            "mysql": mon.db.health_check(),
            "models_available": mon.get_model_availability(),
            "dataset": get_dataset_statistics(),
        }
    )


# ---------------------------------------------------------------------------
# Camera & Live Monitoring
# ---------------------------------------------------------------------------
@api_bp.post("/camera/start")
def start_camera():
    mon = _monitoring()
    body = request.get_json(silent=True) or {}
    camera_index = body.get("camera_index")
    model_key = body.get("model")
    try:
        res = mon.start_monitoring(camera_index=camera_index, model_key=model_key)
        return jsonify(res)
    except CameraError as exc:
        return jsonify({"started": False, "error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"started": False, "error": str(exc)}), 400


@api_bp.post("/camera/stop")
def stop_camera():
    mon = _monitoring()
    return jsonify(mon.stop_monitoring())


@api_bp.get("/camera/status")
def camera_status():
    return jsonify(_monitoring().get_latest_state())


@api_bp.get("/camera/stream")
def camera_stream():
    mon = _monitoring()
    return Response(
        mon.mjpeg_frame_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@api_bp.post("/monitoring/model")
def switch_active_model():
    mon = _monitoring()
    body = request.get_json(silent=True) or {}
    model_key = body.get("model", "")
    try:
        active = mon.set_active_model(model_key)
        return jsonify({"active_model": active})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_bp.get("/monitoring/latest")
def monitoring_latest():
    return jsonify(_monitoring().get_latest_state())


# ---------------------------------------------------------------------------
# Feature Extraction, Predictions & Explainable AI
# ---------------------------------------------------------------------------
@api_bp.post("/features/extract")
def extract_features():
    body = request.get_json(silent=True) or {}
    landmarks = body.get("landmarks")
    if landmarks is None:
        return jsonify({"error": "Missing 'landmarks' array (33x4 or 132 floats)."}), 400
    try:
        arr = np.asarray(landmarks, dtype=np.float32)
        extractor = PostureFeatureExtractor()
        meas = extractor.extract(arr, timestamp_s=body.get("timestamp_s"))
        return jsonify({"measurements": meas.to_dict(), "vector": meas.to_vector().tolist()})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@api_bp.post("/predict")
def predict_posture():
    mon = _monitoring()
    body = request.get_json(silent=True) or {}
    model_key = body.get("model", mon.get_latest_state().get("active_model", "ann"))

    frame_bgr = None
    if body.get("image_base64"):
        try:
            frame_bgr = _decode_base64_bgr(body["image_base64"])
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    try:
        result = mon.predict_with_model(
            model_key=model_key,
            feature_vector=body.get("features"),
            landmarks_vector=body.get("landmarks"),
            sequence_matrix=body.get("sequence"),
            frame_bgr=frame_bgr,
        )
        return jsonify(result)
    except ModelNotTrainedError as exc:
        return jsonify({"error": str(exc), "model_trained": False}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_bp.post("/xai/explain")
def explain_prediction():
    mon = _monitoring()
    body = request.get_json(silent=True) or {}
    include = tuple(body.get("methods", ["lime", "shap", "gradcam"]))

    features = body.get("features")
    frame_b64 = body.get("image_base64")

    if features is not None or frame_b64 is not None:
        feat_arr = np.asarray(features, dtype=np.float32) if features is not None else None
        frame_bgr = _decode_base64_bgr(frame_b64) if frame_b64 else None
        try:
            res = mon.xai_service.explain_all(
                feature_vector=feat_arr,
                frame_bgr=frame_bgr,
                include=include,
            )
            return jsonify(res)
        except IncompatibleExplainerError as exc:
            return jsonify({"error": str(exc)}), 400

    return jsonify(mon.explain_latest(include=include))


# ---------------------------------------------------------------------------
# Dashboard, Posture History & Alerts
# ---------------------------------------------------------------------------
@api_bp.get("/dashboard/stats")
def dashboard_stats():
    mon = _monitoring()
    stats = mon.get_dashboard_stats()
    stats["model_evaluations"] = load_all_model_evaluations()
    stats["dataset"] = get_dataset_statistics()
    return jsonify(stats)


@api_bp.get("/posture/history")
def posture_history():
    limit = request.args.get("limit", default=60, type=int)
    return jsonify({"items": _monitoring().get_posture_history(limit=limit)})


@api_bp.get("/alerts")
def get_alerts():
    mon = _monitoring()
    limit = request.args.get("limit", default=50, type=int)
    alerts = mon.db.fetch_recent_alerts(limit=limit)
    source = "mysql"
    if alerts is None:
        alerts = mon.alert_engine.get_history(limit=limit)
        source = "session"
    return jsonify(
        {
            "source": source,
            "config": mon.alert_engine.get_config(),
            "alerts": alerts,
        }
    )


@api_bp.put("/alerts/config")
def update_alert_config():
    mon = _monitoring()
    body = request.get_json(silent=True) or {}
    updated = mon.alert_engine.update_config(
        sustained_seconds=body.get("sustained_seconds"),
        cooldown_seconds=body.get("cooldown_seconds"),
        confidence_threshold=body.get("confidence_threshold"),
    )
    return jsonify({"config": updated})


# ---------------------------------------------------------------------------
# Model Comparison & Training
# ---------------------------------------------------------------------------
@api_bp.get("/models/comparison")
def model_comparison():
    evals = load_all_model_evaluations()
    availability = _monitoring().get_model_availability()
    return jsonify({"models": evals, "availability": availability})


@api_bp.post("/models/train")
def train_models():
    mon = _monitoring()
    body = request.get_json(silent=True) or {}
    experiment = body.get("experiment", "all")
    if experiment not in ("all", "static", "temporal"):
        return jsonify({"error": "experiment must be 'all', 'static', or 'temporal'"}), 400

    try:
        result = run_experiments(
            experiment=experiment,
            epochs_static=int(body.get("epochs_static", 30)),
            epochs_temporal=int(body.get("epochs_temporal", 30)),
        )
        mon.invalidate_model_cache()
        for model_key, payload in result["comparison"].items():
            if payload.get("status") == "Evaluated":
                mon.db.log_model_metrics(payload)
        return jsonify(result)
    except DatasetNotReadyError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Dataset Management
# ---------------------------------------------------------------------------
@api_bp.get("/dataset/stats")
def dataset_stats():
    stats = get_dataset_statistics()
    stats["classes"] = list(ACTIVITY_CLASSES)
    return jsonify(stats)


@api_bp.post("/dataset/record")
def record_dataset_sample():
    mon = _monitoring()
    body = request.get_json(silent=True) or {}
    label = body.get("label")
    subject_id = body.get("subject_id", "subject_01")
    duration = float(body.get("duration_seconds", 8.0))
    save_video = bool(body.get("save_video", False))

    if not label:
        return jsonify({"error": "Missing activity 'label'."}), 400

    # Pause live monitor temporarily if running so webcam hardware isn't contended
    was_running = mon.get_latest_state().get("camera_running", False)
    if was_running:
        mon.stop_monitoring()

    collector = CustomDatasetCollector()
    try:
        summary = collector.record_from_webcam(
            label=label,
            subject_id=subject_id,
            duration_seconds=max(2.0, min(30.0, duration)),
            save_video=save_video,
            show_preview=False,
            camera_index=mon.camera_config.camera_index,
        )
        mon.db.log_dataset_record(
            recording_id=summary.recording_id,
            subject_id=summary.subject_id,
            source="custom_webcam",
            label=summary.label,
            total_frames=summary.total_frames,
            detected_frames=summary.detected_frames,
            csv_path=summary.csv_path,
        )
        return jsonify({"recording": summary.to_dict(), "dataset": get_dataset_statistics()})
    except (CameraError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    finally:
        if was_running:
            try:
                mon.start_monitoring()
            except CameraError:
                pass


@api_bp.post("/dataset/prepare")
def prepare_dataset_splits():
    body = request.get_json(silent=True) or {}
    group_by = body.get("group_by", "recording_id")
    seq_len = int(body.get("sequence_length", 30))
    stride = int(body.get("stride", 5))
    try:
        summary = prepare_all_splits(group_by=group_by, sequence_length=seq_len, stride=stride)
        return jsonify({"summary": summary, "dataset": get_dataset_statistics()})
    except DatasetNotReadyError as exc:
        return jsonify({"error": str(exc)}), 400


@api_bp.get("/dataset/export")
def export_dataset_csv():
    master_csv = get_master_features_csv()
    if not master_csv.exists():
        try:
            prepare_all_splits()
        except DatasetNotReadyError as exc:
            return jsonify({"error": str(exc)}), 404

    content = master_csv.read_text(encoding="utf-8")
    return Response(
        content,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=master_posture_dataset.csv"},
    )


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
@api_bp.get("/reports/summary")
def reports_summary():
    return jsonify(build_comprehensive_report(_monitoring()))


@api_bp.get("/reports/export")
def reports_export():
    fmt = request.args.get("format", default="csv").lower()
    report = build_comprehensive_report(_monitoring())
    if fmt == "markdown" or fmt == "md":
        return Response(
            export_report_markdown(report),
            mimetype="text/markdown",
            headers={"Content-Disposition": "attachment; filename=ergonomic_ai_report.md"},
        )
    if fmt == "json":
        return jsonify(report)
    return Response(
        export_report_csv(report),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=ergonomic_ai_report.csv"},
    )
