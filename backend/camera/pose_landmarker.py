"""
MediaPipe Pose Landmarker wrapper and 33-point skeleton renderer.

Supports:
1. Official MediaPipe Tasks API (`mediapipe.tasks.vision.PoseLandmarker`) with
   `pose_landmarker_lite.task` / `full` / `heavy` models (auto-downloaded if missing).
2. Automatic fallback to `mediapipe.solutions.pose.Pose` if the `.task` bundle is
   unavailable offline and `solutions.pose` exists in the installed MediaPipe build.

Extracts all 33 normalized body landmarks: (x, y, z, visibility).
"""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from backend.utils.config import (
    MEDIAPIPE_LANDMARK_NAMES,
    POSE_MODEL_CACHE_DIR,
    CameraConfig,
)
from backend.utils.logger import get_logger

logger = get_logger(__name__)

# Official Google MediaPipe Pose Landmarker Task model URLs
POSE_LANDMARKER_URLS: dict[str, str] = {
    "lite": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
    "full": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    ),
    "heavy": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
    ),
}

# Standard 33-point MediaPipe Pose skeleton topology (pairs of landmark indices)
POSE_SKELETON_CONNECTIONS: tuple[tuple[int, int], ...] = (
    # Face
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left Arm
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    # Right Arm
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    # Left Leg
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    # Right Leg
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
)


class PoseLandmarkerError(RuntimeError):
    """Raised when MediaPipe Pose Landmarker initialization or inference fails."""


@dataclass(frozen=True)
class BodyLandmark:
    """Single normalized body landmark from MediaPipe Pose (33 total)."""

    index: int
    name: str
    x: float
    y: float
    z: float
    visibility: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "x": round(self.x, 6),
            "y": round(self.y, 6),
            "z": round(self.z, 6),
            "visibility": round(self.visibility, 4),
        }


@dataclass
class PoseDetectionResult:
    """Structured output for a single frame processed by PoseLandmarker."""

    detected: bool
    landmarks: list[BodyLandmark]
    timestamp_ms: int
    backend: str
    inference_time_ms: float

    def to_flat_vector(self) -> np.ndarray:
        """
        Return a 132-element float32 vector [x0, y0, z0, vis0, ..., x32, y32, z32, vis32].
        Returns zeros if no human pose was detected.
        """
        if not self.detected or len(self.landmarks) != 33:
            return np.zeros(33 * 4, dtype=np.float32)
        arr = np.empty((33, 4), dtype=np.float32)
        for lm in self.landmarks:
            arr[lm.index, 0] = lm.x
            arr[lm.index, 1] = lm.y
            arr[lm.index, 2] = lm.z
            arr[lm.index, 3] = lm.visibility
        return arr.reshape(-1)

    def to_landmark_dict(self) -> dict[str, BodyLandmark]:
        """Return landmarks keyed by canonical MediaPipe landmark name."""
        return {lm.name: lm for lm in self.landmarks}


def ensure_pose_task_model(
    variant: str = "lite",
    cache_dir: Path | None = None,
    auto_download: bool = True,
) -> Path | None:
    """
    Ensure the requested MediaPipe Pose Landmarker `.task` file exists locally.

    Returns the Path to the `.task` file, or None if unavailable and download fails.
    """
    variant_key = variant.lower().strip()
    if variant_key not in POSE_LANDMARKER_URLS:
        raise ValueError(
            f"Unsupported pose model variant '{variant}'. "
            f"Expected one of: {list(POSE_LANDMARKER_URLS.keys())}"
        )

    target_dir = cache_dir or POSE_MODEL_CACHE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / f"pose_landmarker_{variant_key}.task"

    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path

    if not auto_download:
        return None

    url = POSE_LANDMARKER_URLS[variant_key]
    logger.info("Downloading MediaPipe Pose Landmarker (%s) to %s ...", variant_key, model_path)
    tmp_path = model_path.with_suffix(".task.part")
    try:
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(model_path)
        logger.info("Downloaded Pose Landmarker model successfully (%d bytes).", model_path.stat().st_size)
        return model_path
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        logger.warning("Could not download Pose Landmarker `.task` model: %s", exc)
        return None


class MediaPipePoseLandmarker:
    """
    Real-time MediaPipe Pose Landmarker supporting 33-point human pose extraction.

    Automatically uses the MediaPipe Tasks `PoseLandmarker` API (preferred) when the
    `.task` model asset is available, and falls back to `mp.solutions.pose.Pose` if
    running offline without a cached `.task` bundle.
    """

    def __init__(
        self,
        config: CameraConfig | None = None,
        running_mode: str = "VIDEO",
        auto_download_model: bool = True,
    ) -> None:
        self.config = config or CameraConfig()
        self.running_mode = running_mode.upper()
        if self.running_mode not in ("VIDEO", "IMAGE"):
            raise ValueError("running_mode must be 'VIDEO' or 'IMAGE'")

        self._backend: str = ""
        self._landmarker: Any = None
        self._last_timestamp_ms: int = -1
        self._closed: bool = False

        self._initialize_backend(auto_download_model=auto_download_model)

    @property
    def backend_name(self) -> str:
        """Return active MediaPipe backend identifier."""
        return self._backend

    def _initialize_backend(self, auto_download_model: bool) -> None:
        model_path = ensure_pose_task_model(
            variant=self.config.pose_model_variant,
            auto_download=auto_download_model,
        )

        # Prefer official MediaPipe Tasks PoseLandmarker API (CPU delegate for predictable laptop execution)
        if model_path is not None and hasattr(mp, "tasks"):
            try:
                base_options = mp.tasks.BaseOptions(
                    model_asset_buffer=model_path.read_bytes(),
                    delegate=mp.tasks.BaseOptions.Delegate.CPU,
                )
                vision = mp.tasks.vision
                mp_mode = (
                    vision.RunningMode.VIDEO
                    if self.running_mode == "VIDEO"
                    else vision.RunningMode.IMAGE
                )
                options = vision.PoseLandmarkerOptions(
                    base_options=base_options,
                    running_mode=mp_mode,
                    num_poses=1,  # Detect one human body initially
                    min_pose_detection_confidence=self.config.min_detection_confidence,
                    min_pose_presence_confidence=self.config.min_presence_confidence,
                    min_tracking_confidence=self.config.min_tracking_confidence,
                    output_segmentation_masks=False,
                )
                self._landmarker = vision.PoseLandmarker.create_from_options(options)
                self._backend = f"mediapipe.tasks.PoseLandmarker({self.config.pose_model_variant},{self.running_mode})"
                logger.info("Initialized %s", self._backend)
                return
            except Exception as exc:
                logger.warning("Tasks PoseLandmarker initialization failed (%s); trying solutions fallback.", exc)

        # Fallback to mp.solutions.pose if Tasks model asset is unavailable
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            static_mode = self.running_mode == "IMAGE"
            model_complexity = {"lite": 0, "full": 1, "heavy": 2}.get(
                self.config.pose_model_variant, 1
            )
            self._landmarker = mp.solutions.pose.Pose(
                static_image_mode=static_mode,
                model_complexity=model_complexity,
                enable_segmentation=False,
                min_detection_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
            )
            self._backend = f"mediapipe.solutions.Pose(complexity={model_complexity})"
            logger.info("Initialized %s", self._backend)
            return

        raise PoseLandmarkerError(
            "Unable to initialize MediaPipe Pose Landmarker. "
            "Neither the `.task` asset nor `mp.solutions.pose` is available."
        )

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> PoseDetectionResult:
        """
        Run pose landmark detection on a single BGR frame.

        Args:
            frame_bgr: OpenCV BGR image (H x W x 3, uint8).
            timestamp_ms: Optional monotonic timestamp in milliseconds for VIDEO mode.

        Returns:
            PoseDetectionResult with all 33 BodyLandmark objects when a pose is found.
        """
        if self._closed:
            raise PoseLandmarkerError("PoseLandmarker has already been closed.")
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame is empty or None.")

        t_start = time.perf_counter()

        # Ensure strictly monotonically increasing timestamp in milliseconds
        now_ms = int(time.monotonic() * 1000) if timestamp_ms is None else int(timestamp_ms)
        if now_ms <= self._last_timestamp_ms:
            now_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = now_ms

        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        landmarks: list[BodyLandmark] = []
        if self._backend.startswith("mediapipe.tasks"):
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            if self.running_mode == "VIDEO":
                result = self._landmarker.detect_for_video(mp_image, now_ms)
            else:
                result = self._landmarker.detect(mp_image)

            if result.pose_landmarks and len(result.pose_landmarks) > 0:
                raw_landmarks = result.pose_landmarks[0]
                landmarks = self._convert_landmarks(raw_landmarks)
        else:
            result = self._landmarker.process(rgb_frame)
            if result.pose_landmarks and result.pose_landmarks.landmark:
                raw_landmarks = result.pose_landmarks.landmark
                landmarks = self._convert_landmarks(raw_landmarks)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return PoseDetectionResult(
            detected=(len(landmarks) == 33),
            landmarks=landmarks,
            timestamp_ms=now_ms,
            backend=self._backend,
            inference_time_ms=elapsed_ms,
        )

    @staticmethod
    def _convert_landmarks(raw_landmarks: Any) -> list[BodyLandmark]:
        """Convert MediaPipe landmark sequence into validated 33 BodyLandmark records."""
        converted: list[BodyLandmark] = []
        count = min(len(raw_landmarks), len(MEDIAPIPE_LANDMARK_NAMES))
        for idx in range(count):
            lm = raw_landmarks[idx]
            vis = getattr(lm, "visibility", None)
            if vis is None:
                vis = getattr(lm, "presence", 0.0)
            converted.append(
                BodyLandmark(
                    index=idx,
                    name=MEDIAPIPE_LANDMARK_NAMES[idx],
                    x=float(lm.x),
                    y=float(lm.y),
                    z=float(lm.z),
                    visibility=float(vis if vis is not None else 0.0),
                )
            )
        return converted

    @staticmethod
    def draw_skeleton(
        frame_bgr: np.ndarray,
        pose_result: PoseDetectionResult,
        visibility_threshold: float = 0.35,
        draw_indices: bool = False,
    ) -> np.ndarray:
        """
        Draw the 33-point skeleton and landmark nodes onto a copy of the BGR frame.

        Color palette follows a clean blue/white ergonomic theme:
        - Bones: crisp cyan-blue lines
        - High-visibility joints: bright white core with blue ring
        - Low-visibility joints: muted amber markers
        """
        annotated = frame_bgr.copy()
        if not pose_result.detected or len(pose_result.landmarks) != 33:
            return annotated

        height, width = annotated.shape[:2]
        pixel_coords: dict[int, tuple[int, int, float]] = {}

        for lm in pose_result.landmarks:
            px = int(np.clip(lm.x * width, 0, width - 1))
            py = int(np.clip(lm.y * height, 0, height - 1))
            pixel_coords[lm.index] = (px, py, lm.visibility)

        # Draw skeleton connections
        for start_idx, end_idx in POSE_SKELETON_CONNECTIONS:
            x1, y1, v1 = pixel_coords[start_idx]
            x2, y2, v2 = pixel_coords[end_idx]
            if v1 >= visibility_threshold and v2 >= visibility_threshold:
                cv2.line(annotated, (x1, y1), (x2, y2), (235, 165, 37), 2, cv2.LINE_AA)

        # Draw all 33 landmark points
        for idx, (px, py, vis) in pixel_coords.items():
            if vis >= visibility_threshold:
                cv2.circle(annotated, (px, py), 5, (255, 130, 30), -1, cv2.LINE_AA)
                cv2.circle(annotated, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(annotated, (px, py), 3, (0, 180, 255), 1, cv2.LINE_AA)

            if draw_indices and vis >= visibility_threshold:
                cv2.putText(
                    annotated,
                    str(idx),
                    (px + 5, py - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        return annotated

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._closed:
            return
        try:
            if self._landmarker is not None and hasattr(self._landmarker, "close"):
                self._landmarker.close()
        finally:
            self._landmarker = None
            self._closed = True

    def __enter__(self) -> "MediaPipePoseLandmarker":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
