"""
Ergonomic & Model Performance Reporting Service (Phase 8).

Compiles real session statistics, alert history, dataset summaries, and model
evaluation metrics into exportable JSON, CSV, and Markdown reports.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any

from backend.datasets.preprocessor import get_dataset_statistics
from backend.models.evaluation import load_all_model_evaluations
from backend.services.monitoring_service import MonitoringService


def build_comprehensive_report(monitoring: MonitoringService) -> dict[str, Any]:
    """Assemble a complete real-time system & model evaluation report."""
    dashboard = monitoring.get_dashboard_stats()
    evaluations = load_all_model_evaluations()
    dataset_stats = get_dataset_statistics()
    alerts = monitoring.db.fetch_recent_alerts(limit=100)
    if alerts is None:
        alerts = monitoring.alert_engine.get_history(limit=100)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "disclaimer": (
            "Educational and ergonomic awareness tool only. "
            "Not intended for medical or clinical diagnosis."
        ),
        "session_summary": {
            "total_detections": dashboard["total_detections"],
            "active_model": dashboard["active_model"],
            "posture_statistics": dashboard["posture_statistics"],
            "total_alerts": len(alerts),
        },
        "dataset_summary": dataset_stats,
        "model_evaluations": evaluations,
        "recent_alerts": alerts[:50],
    }


def export_report_csv(report: dict[str, Any]) -> str:
    """Export model evaluation comparison & alert summary as CSV text."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Model Key",
            "Model Name",
            "Experiment",
            "Status",
            "Test Samples",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "Inference Time (ms)",
            "FPS Capacity",
            "Memory (MB)",
        ]
    )
    for key, m in report["model_evaluations"].items():
        writer.writerow(
            [
                key,
                m.get("display_name"),
                m.get("experiment"),
                m.get("status"),
                m.get("test_samples", 0),
                m.get("accuracy") if m.get("accuracy") is not None else "Not evaluated",
                m.get("precision") if m.get("precision") is not None else "Not evaluated",
                m.get("recall") if m.get("recall") is not None else "Not evaluated",
                m.get("f1_score") if m.get("f1_score") is not None else "Not evaluated",
                m.get("inference_time_ms") if m.get("inference_time_ms") is not None else "Not evaluated",
                m.get("fps_capacity") if m.get("fps_capacity") is not None else "Not evaluated",
                m.get("memory_usage_mb") if m.get("memory_usage_mb") is not None else "Not evaluated",
            ]
        )
    return buf.getvalue()


def export_report_markdown(report: dict[str, Any]) -> str:
    """Generate a clean Markdown performance and ergonomic report."""
    lines = [
        "# Explainable AI Ergonomic Risk Analysis Report",
        "",
        f"**Generated At:** `{report['generated_at']}`",
        "",
        f"> **Disclaimer:** {report['disclaimer']}",
        "",
        "## 1. Model Performance Comparison",
        "",
        "| Model | Experiment | Status | Accuracy | Precision | Recall | F1-Score | Inference (ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for m in report["model_evaluations"].values():
        if m.get("status") == "Evaluated":
            lines.append(
                f"| {m['display_name']} | {m['experiment']} | Evaluated | "
                f"{m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
                f"{m['f1_score']:.4f} | {m['inference_time_ms']} |"
            )
        else:
            lines.append(
                f"| {m['display_name']} | {m['experiment']} | Not evaluated | - | - | - | - | - |"
            )

    ds = report["dataset_summary"]
    lines.extend(
        [
            "",
            "## 2. Dataset Summary",
            f"- **Ready:** {ds.get('ready')}",
            f"- **Total Frames:** {ds.get('total_frames', 0)}",
            f"- **Total Recordings:** {ds.get('total_recordings', 0)}",
            f"- **Total Subjects:** {ds.get('total_subjects', 0)}",
            "",
            "## 3. Session & Alert Summary",
            f"- **Total Detections:** {report['session_summary']['total_detections']}",
            f"- **Total Alerts Recorded:** {report['session_summary']['total_alerts']}",
        ]
    )
    return "\n".join(lines)
