"""
OpenCV Webcam Capture and Real-Time Pose Pipeline.

Provides:
- Safe Windows webcam initialization (DirectShow preferred, default fallback)
- Real-time FPS calculation
- Graceful camera error handling (missing camera, busy device, dropped frames)
- Clean start/stop lifecycle for both standalone testing and Flask streaming
"""

from __future__ import annotations

import platform
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from backend.camera.pose_landmarker import MediaPipePoseLandmarker, PoseDetectionResult
from backend.utils.config import CameraConfig
from backend.utils.logger import get_logger

logger = get_logger(__name__)


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened, configured, or read."""


@dataclass
class FramePacket:
    """Container for a single processed webcam frame and pose detection metadata."""

    raw_frame: np.ndarray
    annotated_frame: np.ndarray
    pose_result: PoseDetectionResult
    fps: float
    frame_number: int


class FPSCounter:
    """Sliding-window FPS calculator for accurate real-time throughput tracking."""

    def __init__(self, window_size: int = 30) -> None:
        self._timestamps: deque[float] = deque(maxlen=max(2, window_size))

    def tick(self) -> float:
        now = time.perf_counter()
        self._timestamps.append(now)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0.0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def reset(self) -> None:
        self._timestamps.clear()


class WebcamStream:
    """
    Thread-safe OpenCV webcam wrapper with explicit start/stop and error recovery.
    """

    def __init__(self, config: CameraConfig | None = None) -> None:
        self.config = config or CameraConfig()
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._running = False
        self._last_error: str | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running and self._cap is not None and self._cap.isOpened()

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def start(self) -> None:
        """Open the configured webcam device and apply capture resolution/FPS."""
        with self._lock:
            if self._running and self._cap is not None and self._cap.isOpened():
                return

            self._last_error = None
            cap = self._open_capture(self.config.camera_index)
            if cap is None or not cap.isOpened():
                msg = (
                    f"Could not open webcam at index {self.config.camera_index}. "
                    "Ensure a camera is connected, not used by another app, and camera privacy permissions allow access."
                )
                self._last_error = msg
                raise CameraError(msg)

            # Configure lightweight resolution for 16 GB RAM CPU real-time processing
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            cap.set(cv2.CAP_PROP_FPS, self.config.fps)
            # Minimize internal buffer latency when supported by backend
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Verify at least one readable frame before declaring ready
            ok, test_frame = cap.read()
            if not ok or test_frame is None or test_frame.size == 0:
                cap.release()
                msg = (
                    f"Webcam index {self.config.camera_index} opened, but failed to deliver frames."
                )
                self._last_error = msg
                raise CameraError(msg)

            self._cap = cap
            self._running = True
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            logger.info(
                "Webcam started (index=%d, resolution=%dx%d)",
                self.config.camera_index,
                actual_w,
                actual_h,
            )

    @staticmethod
    def _open_capture(camera_index: int) -> cv2.VideoCapture | None:
        """Try DirectShow first on Windows for fast, reliable startup, then fallback to default."""
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if cap is not None and cap.isOpened():
                return cap
            if cap is not None:
                cap.release()

        cap = cv2.VideoCapture(camera_index)
        return cap

    def read_frame(self) -> np.ndarray:
        """Read a single BGR frame from the active webcam."""
        with self._lock:
            if not self._running or self._cap is None or not self._cap.isOpened():
                raise CameraError("Webcam is not running.")
            ok, frame = self._cap.read()

        if not ok or frame is None or frame.size == 0:
            msg = "Failed to read frame from webcam (device disconnected or busy)."
            self._last_error = msg
            raise CameraError(msg)

        return frame

    def stop(self) -> None:
        """Stop the webcam and release the OpenCV capture handle."""
        with self._lock:
            self._running = False
            if self._cap is not None:
                try:
                    self._cap.release()
                finally:
                    self._cap = None
        logger.info("Webcam stopped.")

    def __enter__(self) -> "WebcamStream":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()


class WebcamPosePipeline:
    """
    Combines WebcamStream + MediaPipePoseLandmarker + FPSCounter into a single
    reusable real-time pipeline for Phase 1 testing and downstream API streaming.
    """

    def __init__(
        self,
        config: CameraConfig | None = None,
        auto_download_model: bool = True,
    ) -> None:
        self.config = config or CameraConfig()
        self.webcam = WebcamStream(self.config)
        self.landmarker = MediaPipePoseLandmarker(
            config=self.config,
            running_mode="VIDEO",
            auto_download_model=auto_download_model,
        )
        self.fps_counter = FPSCounter(window_size=30)
        self._frame_number = 0
        self._stop_event = threading.Event()

    def start(self) -> None:
        self._stop_event.clear()
        self.fps_counter.reset()
        self._frame_number = 0
        self.webcam.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.webcam.stop()

    def close(self) -> None:
        self.stop()
        self.landmarker.close()

    @property
    def is_running(self) -> bool:
        return self.webcam.is_running and not self._stop_event.is_set()

    def process_next_frame(self, draw_indices: bool = False) -> FramePacket:
        """Capture one frame, extract 33 landmarks, render skeleton, and compute FPS."""
        frame = self.webcam.read_frame()
        # Mirror horizontally for natural webcam UX
        frame = cv2.flip(frame, 1)
        pose_result = self.landmarker.detect(frame)
        annotated = self.landmarker.draw_skeleton(
            frame, pose_result, draw_indices=draw_indices
        )
        fps = self.fps_counter.tick()
        self._frame_number += 1

        self._draw_hud(annotated, pose_result, fps)
        return FramePacket(
            raw_frame=frame,
            annotated_frame=annotated,
            pose_result=pose_result,
            fps=fps,
            frame_number=self._frame_number,
        )

    @staticmethod
    def _draw_hud(
        frame: np.ndarray,
        pose_result: PoseDetectionResult,
        fps: float,
    ) -> None:
        """Overlay clean FPS, landmark count, and detection status HUD on the frame."""
        status_text = (
            f"Pose: DETECTED ({len(pose_result.landmarks)}/33 pts)"
            if pose_result.detected
            else "Pose: NO BODY DETECTED"
        )
        status_color = (80, 220, 120) if pose_result.detected else (60, 140, 255)

        cv2.rectangle(frame, (10, 10), (340, 88), (20, 28, 42), -1)
        cv2.rectangle(frame, (10, 10), (340, 88), (220, 140, 40), 1)
        cv2.putText(
            frame,
            f"FPS: {fps:.1f} | Inf: {pose_result.inference_time_ms:.1f} ms",
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            status_text,
            (20, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            status_color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Press 'q' or ESC to stop camera",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (190, 205, 225),
            1,
            cv2.LINE_AA,
        )

    def __enter__(self) -> "WebcamPosePipeline":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
