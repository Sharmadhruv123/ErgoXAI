"""
Real-Time Sustained Posture Alert Engine (Phase 8).

Features:
- Temporal majority smoothing over a sliding window so single noisy frames never trigger alerts.
- Tracks continuous duration of potentially risky postures (`slouching`, `forward_leaning`, `neck_bending`).
- Enforces configurable `sustained_seconds`, `cooldown_seconds`, and `confidence_threshold`.
- Prevents per-frame alert spam and maintains structured alert history.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from backend.utils.config import AlertConfig, CLASS_DISPLAY_NAMES, RISKY_POSTURES


@dataclass
class AlertRecord:
    id: str
    posture_label: str
    display_name: str
    severity: str
    duration_seconds: float
    confidence: float
    model_used: str
    message: str
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "posture_label": self.posture_label,
            "display_name": self.display_name,
            "severity": self.severity,
            "duration_seconds": round(self.duration_seconds, 2),
            "confidence": round(self.confidence, 4),
            "model_used": self.model_used,
            "message": self.message,
            "timestamp": self.timestamp,
        }


class PostureAlertEngine:
    """Temporal-smoothing alert engine for sustained ergonomic risk awareness."""

    def __init__(
        self,
        config: AlertConfig | None = None,
        smoothing_window: int = 5,
    ) -> None:
        cfg = config or AlertConfig()
        self.sustained_seconds = cfg.sustained_seconds
        self.cooldown_seconds = cfg.cooldown_seconds
        self.confidence_threshold = cfg.confidence_threshold
        self.smoothing_window = max(3, smoothing_window)

        self._lock = threading.Lock()
        self._label_buffer: deque[str] = deque(maxlen=self.smoothing_window)
        self._active_risk_label: str | None = None
        self._risk_start_time: float | None = None
        self._last_alert_time: dict[str, float] = {}
        self._history: deque[AlertRecord] = deque(maxlen=500)

    def update_config(
        self,
        sustained_seconds: float | None = None,
        cooldown_seconds: float | None = None,
        confidence_threshold: float | None = None,
    ) -> dict[str, float]:
        with self._lock:
            if sustained_seconds is not None:
                self.sustained_seconds = max(1.0, float(sustained_seconds))
            if cooldown_seconds is not None:
                self.cooldown_seconds = max(2.0, float(cooldown_seconds))
            if confidence_threshold is not None:
                self.confidence_threshold = max(0.1, min(0.99, float(confidence_threshold)))
            return self.get_config()

    def get_config(self) -> dict[str, float]:
        return {
            "sustained_seconds": self.sustained_seconds,
            "cooldown_seconds": self.cooldown_seconds,
            "confidence_threshold": self.confidence_threshold,
            "smoothing_window": float(self.smoothing_window),
        }

    def process_prediction(
        self,
        predicted_class: str | None,
        confidence: float | None,
        model_used: str = "ann",
        now_s: float | None = None,
    ) -> dict[str, Any]:
        """
        Evaluate a smoothed posture prediction and emit an alert only when a risky posture
        persists continuously past `sustained_seconds` and outside cooldown.
        """
        current_time = time.monotonic() if now_s is None else float(now_s)

        with self._lock:
            if not predicted_class or confidence is None or confidence < self.confidence_threshold:
                # Uncertain or absent prediction does not abruptly trigger alerts; reset on clear safe frames
                return {
                    "smoothed_class": self._label_buffer[-1] if self._label_buffer else None,
                    "active_risk": self._active_risk_label is not None,
                    "active_risk_label": self._active_risk_label,
                    "current_risk_duration_s": (
                        round(current_time - self._risk_start_time, 2)
                        if self._risk_start_time is not None
                        else 0.0
                    ),
                    "new_alert": None,
                }

            self._label_buffer.append(predicted_class)
            # Majority vote over smoothing window prevents single-frame noise alerts
            counts: dict[str, int] = {}
            for lbl in self._label_buffer:
                counts[lbl] = counts.get(lbl, 0) + 1
            smoothed_class = max(counts, key=counts.get)
            majority_needed = (len(self._label_buffer) // 2) + 1
            if counts[smoothed_class] < majority_needed:
                smoothed_class = predicted_class

            if smoothed_class not in RISKY_POSTURES:
                self._active_risk_label = None
                self._risk_start_time = None
                return {
                    "smoothed_class": smoothed_class,
                    "active_risk": False,
                    "active_risk_label": None,
                    "current_risk_duration_s": 0.0,
                    "new_alert": None,
                }

            # Risky posture observed
            if self._active_risk_label != smoothed_class:
                self._active_risk_label = smoothed_class
                self._risk_start_time = current_time
                duration = 0.0
            else:
                duration = current_time - (self._risk_start_time or current_time)

            new_alert: AlertRecord | None = None
            last_fired = self._last_alert_time.get(smoothed_class, -1e9)
            if duration >= self.sustained_seconds and (current_time - last_fired) >= self.cooldown_seconds:
                severity = "high" if duration >= (self.sustained_seconds * 2.0) else "medium"
                display = CLASS_DISPLAY_NAMES.get(smoothed_class, smoothed_class)
                new_alert = AlertRecord(
                    id=uuid.uuid4().hex[:12],
                    posture_label=smoothed_class,
                    display_name=display,
                    severity=severity,
                    duration_seconds=duration,
                    confidence=float(confidence),
                    model_used=model_used,
                    message=(
                        f"Sustained {display} detected for {duration:.1f}s "
                        f"(model: {model_used.upper()}, confidence: {confidence * 100:.0f}%)."
                    ),
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
                self._last_alert_time[smoothed_class] = current_time
                self._history.appendleft(new_alert)

            return {
                "smoothed_class": smoothed_class,
                "active_risk": True,
                "active_risk_label": self._active_risk_label,
                "current_risk_duration_s": round(duration, 2),
                "new_alert": new_alert.to_dict() if new_alert else None,
            }

    def get_history(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return [item.to_dict() for item in list(self._history)[:limit]]

    def seed_alert(self, record: AlertRecord) -> None:
        with self._lock:
            self._history.appendleft(record)
