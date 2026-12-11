"""
MySQL Database Manager (Phase 8).

Connects to local MySQL 8.0 using environment variables from `.env` (never hardcodes
credentials). Automatically initializes the schema on startup when MySQL is available,
and cleanly degrades to an offline-safe mode (reporting status explicitly) when MySQL
is not running or not yet configured.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import mysql.connector
from mysql.connector import Error as MySQLError

import backend.utils.config  # Ensures .env is loaded even when MySQLManager is used standalone
from backend.utils.config import CLASS_DISPLAY_NAMES
from backend.utils.logger import get_logger

logger = get_logger(__name__)

SCHEMA_SQL_PATH = Path(__file__).resolve().parent / "schema.sql"


class MySQLManager:
    """Manages MySQL connections, schema initialization, and structured persistence."""

    def __init__(self) -> None:
        self.host = os.getenv("MYSQL_HOST", "127.0.0.1")
        self.port = int(os.getenv("MYSQL_PORT", "3306"))
        self.user = os.getenv("MYSQL_USER", "root")
        self.password = os.getenv("MYSQL_PASSWORD", "")
        self.database = os.getenv("MYSQL_DATABASE", "ergonomic_ai_db")
        self._last_error: str | None = None
        self._initialized: bool = False

    def _connect(self, include_db: bool = True) -> mysql.connector.MySQLConnection:
        kwargs: dict[str, Any] = {
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "password": self.password,
            "connection_timeout": 3,
            "autocommit": True,
        }
        if include_db:
            kwargs["database"] = self.database
        return mysql.connector.connect(**kwargs)

    def initialize_schema(self) -> bool:
        """Create database and all tables if MySQL is reachable."""
        try:
            conn = self._connect(include_db=False)
            cur = conn.cursor()
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{self.database}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
            cur.close()
            conn.close()

            conn_db = self._connect(include_db=True)
            cur_db = conn_db.cursor()
            # Strip full-line SQL comments first so semicolons inside comments do not split statements
            clean_lines = [
                line
                for line in SCHEMA_SQL_PATH.read_text(encoding="utf-8").splitlines()
                if not line.lstrip().startswith("--")
            ]
            sql_text = "\n".join(clean_lines)
            for statement in sql_text.split(";"):
                stmt = statement.strip()
                if not stmt:
                    continue
                upper = stmt.upper()
                if upper.startswith("CREATE DATABASE") or upper.startswith("USE "):
                    continue
                cur_db.execute(stmt)
            cur_db.close()
            conn_db.close()
            self._last_error = None
            self._initialized = True
            logger.info("MySQL schema initialized on %s:%s/%s", self.host, self.port, self.database)
            return True
        except MySQLError as exc:
            self._last_error = str(exc)
            self._initialized = False
            logger.warning("MySQL unavailable (%s). Running with local in-session state.", exc)
            return False

    def health_check(self) -> dict[str, Any]:
        """Return real connection status of the MySQL database."""
        try:
            conn = self._connect(include_db=True)
            cur = conn.cursor()
            cur.execute("SELECT 1")
            cur.fetchone()
            cur.close()
            conn.close()
            self._last_error = None
            return {
                "connected": True,
                "host": self.host,
                "port": self.port,
                "database": self.database,
                "error": None,
            }
        except MySQLError as exc:
            self._last_error = str(exc)
            return {
                "connected": False,
                "host": self.host,
                "port": self.port,
                "database": self.database,
                "error": str(exc),
            }

    def log_detection_bundle(
        self,
        session_id: str,
        pose_detected: bool,
        fps: float,
        inference_time_ms: float,
        predicted_class: str | None,
        confidence: float | None,
        model_used: str | None,
        risk_level: str,
        measurements: dict[str, float] | None = None,
        probabilities: dict[str, float] | None = None,
        experiment_type: str = "static",
    ) -> int | None:
        """Persist a detection event, posture measurements, and prediction to MySQL."""
        try:
            conn = self._connect(include_db=True)
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO detection_history
                  (session_id, pose_detected, fps, inference_time_ms, predicted_class, confidence, model_used, risk_level)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    session_id,
                    bool(pose_detected),
                    float(fps),
                    float(inference_time_ms),
                    predicted_class,
                    confidence,
                    model_used,
                    risk_level,
                ),
            )
            det_id = int(cur.lastrowid)

            if measurements:
                cur.execute(
                    """
                    INSERT INTO posture_measurements
                      (detection_id, neck_inclination_deg, torso_inclination_deg,
                       shoulder_alignment_diff, shoulder_roll_deg, hip_alignment_diff,
                       body_symmetry_score, head_to_shoulder_v_dist, head_to_shoulder_h_dist,
                       wrist_velocity, upper_body_velocity, measurements_json)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        det_id,
                        float(measurements.get("neck_inclination_deg", 0.0)),
                        float(measurements.get("torso_inclination_deg", 0.0)),
                        float(measurements.get("shoulder_alignment_diff", 0.0)),
                        float(measurements.get("shoulder_roll_deg", 0.0)),
                        float(measurements.get("hip_alignment_diff", 0.0)),
                        float(measurements.get("body_symmetry_score", 0.0)),
                        float(measurements.get("head_to_shoulder_v_dist", 0.0)),
                        float(measurements.get("head_to_shoulder_h_dist", 0.0)),
                        float(measurements.get("wrist_velocity", 0.0)),
                        float(measurements.get("upper_body_velocity", 0.0)),
                        json.dumps(measurements),
                    ),
                )

            if predicted_class and confidence is not None and model_used:
                cur.execute(
                    """
                    INSERT INTO activity_predictions
                      (detection_id, model_key, experiment_type, predicted_class, confidence, probabilities_json)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (
                        det_id,
                        model_used,
                        experiment_type,
                        predicted_class,
                        float(confidence),
                        json.dumps(probabilities or {}),
                    ),
                )

            cur.close()
            conn.close()
            return det_id
        except MySQLError as exc:
            self._last_error = str(exc)
            return None

    def log_alert(
        self,
        posture_label: str,
        severity: str,
        duration_seconds: float,
        confidence: float | None,
        model_used: str | None,
        message: str,
    ) -> int | None:
        try:
            conn = self._connect(include_db=True)
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO alerts
                  (posture_label, severity, duration_seconds, confidence, model_used, message)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (posture_label, severity, float(duration_seconds), confidence, model_used, message),
            )
            alert_id = int(cur.lastrowid)
            cur.close()
            conn.close()
            return alert_id
        except MySQLError as exc:
            self._last_error = str(exc)
            return None

    def log_model_metrics(self, eval_payload: dict[str, Any]) -> None:
        try:
            conn = self._connect(include_db=True)
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO model_metrics
                  (model_key, experiment_type, status, test_samples, accuracy, precision_macro,
                   recall_macro, f1_macro, inference_time_ms, fps_capacity, memory_usage_mb, confusion_matrix_json)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    eval_payload["model_key"],
                    eval_payload.get("experiment", "unknown"),
                    eval_payload.get("status", "Evaluated"),
                    int(eval_payload.get("test_samples", 0)),
                    eval_payload.get("accuracy"),
                    eval_payload.get("precision"),
                    eval_payload.get("recall"),
                    eval_payload.get("f1_score"),
                    eval_payload.get("inference_time_ms"),
                    eval_payload.get("fps_capacity"),
                    eval_payload.get("memory_usage_mb"),
                    json.dumps(eval_payload.get("confusion_matrix")),
                ),
            )
            cur.close()
            conn.close()
        except MySQLError as exc:
            self._last_error = str(exc)

    def log_dataset_record(
        self,
        recording_id: str,
        subject_id: str,
        source: str,
        label: str,
        total_frames: int,
        detected_frames: int,
        csv_path: str,
    ) -> None:
        try:
            conn = self._connect(include_db=True)
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO dataset_records
                  (recording_id, subject_id, source, label, total_frames, detected_frames, csv_path)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                  detected_frames = VALUES(detected_frames),
                  total_frames = VALUES(total_frames)
                """,
                (recording_id, subject_id, source, label, total_frames, detected_frames, csv_path),
            )
            cur.close()
            conn.close()
        except MySQLError as exc:
            self._last_error = str(exc)

    def fetch_recent_alerts(self, limit: int = 50) -> list[dict[str, Any]] | None:
        try:
            conn = self._connect(include_db=True)
            cur = conn.cursor(dictionary=True)
            cur.execute(
                """
                SELECT id, posture_label, severity, duration_seconds, confidence, model_used,
                       message, acknowledged, created_at
                FROM alerts
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (int(limit),),
            )
            rows = cur.fetchall()
            cur.close()
            conn.close()
            for row in rows:
                dt = row.pop("created_at", None)
                row["timestamp"] = dt.isoformat() + "Z" if dt is not None else None
                row["display_name"] = CLASS_DISPLAY_NAMES.get(
                    row.get("posture_label", ""), row.get("posture_label", "")
                )
            return list(rows)
        except MySQLError as exc:
            self._last_error = str(exc)
            return None

    def fetch_recent_detections(self, limit: int = 100) -> list[dict[str, Any]] | None:
        try:
            conn = self._connect(include_db=True)
            cur = conn.cursor(dictionary=True)
            cur.execute(
                """
                SELECT d.id, d.pose_detected, d.fps, d.inference_time_ms, d.predicted_class,
                       d.confidence, d.model_used, d.risk_level, d.created_at,
                       m.neck_inclination_deg, m.torso_inclination_deg,
                       m.shoulder_alignment_diff, m.body_symmetry_score
                FROM detection_history d
                LEFT JOIN posture_measurements m ON m.detection_id = d.id
                ORDER BY d.created_at DESC
                LIMIT %s
                """,
                (int(limit),),
            )
            rows = cur.fetchall()
            cur.close()
            conn.close()
            for row in rows:
                dt = row.pop("created_at", None)
                row["timestamp"] = dt.isoformat() + "Z" if dt is not None else None
            return list(rows)
        except MySQLError as exc:
            self._last_error = str(exc)
            return None
