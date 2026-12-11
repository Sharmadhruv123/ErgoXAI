"""Unit and integration tests for Phase 1: MediaPipe Pose Landmarker & Webcam integration."""

from __future__ import annotations

import numpy as np
import pytest

from backend.camera.pose_landmarker import (
    BodyLandmark,
    MediaPipePoseLandmarker,
    PoseDetectionResult,
)
from backend.camera.webcam_stream import CameraError, FPSCounter, WebcamStream
from backend.utils.config import CameraConfig, MEDIAPIPE_LANDMARK_NAMES


def test_landmark_names_count() -> None:
    assert len(MEDIAPIPE_LANDMARK_NAMES) == 33
    assert MEDIAPIPE_LANDMARK_NAMES[0] == "nose"
    assert MEDIAPIPE_LANDMARK_NAMES[11] == "left_shoulder"
    assert MEDIAPIPE_LANDMARK_NAMES[12] == "right_shoulder"
    assert MEDIAPIPE_LANDMARK_NAMES[23] == "left_hip"
    assert MEDIAPIPE_LANDMARK_NAMES[24] == "right_hip"


def test_pose_detection_result_flat_vector() -> None:
    landmarks = [
        BodyLandmark(
            index=i,
            name=MEDIAPIPE_LANDMARK_NAMES[i],
            x=0.1 * i,
            y=0.2,
            z=-0.05,
            visibility=0.95,
        )
        for i in range(33)
    ]
    result = PoseDetectionResult(
        detected=True,
        landmarks=landmarks,
        timestamp_ms=100,
        backend="test",
        inference_time_ms=1.5,
    )
    vec = result.to_flat_vector()
    assert vec.shape == (132,)
    assert np.isclose(vec[0], 0.0)
    assert np.isclose(vec[3], 0.95)
    assert len(result.to_landmark_dict()) == 33


def test_draw_skeleton_preserves_shape() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    landmarks = [
        BodyLandmark(
            index=i,
            name=MEDIAPIPE_LANDMARK_NAMES[i],
            x=0.5,
            y=0.5,
            z=0.0,
            visibility=0.9,
        )
        for i in range(33)
    ]
    result = PoseDetectionResult(
        detected=True,
        landmarks=landmarks,
        timestamp_ms=1,
        backend="test",
        inference_time_ms=1.0,
    )
    drawn = MediaPipePoseLandmarker.draw_skeleton(frame, result, draw_indices=True)
    assert drawn.shape == frame.shape
    # Drawn image should differ from pure black frame because landmarks/lines were drawn
    assert int(drawn.sum()) > 0


def test_fps_counter() -> None:
    fps = FPSCounter(window_size=5)
    assert fps.tick() == 0.0
    val = fps.tick()
    assert val >= 0.0


def test_invalid_camera_raises_camera_error() -> None:
    stream = WebcamStream(CameraConfig(camera_index=99))
    with pytest.raises(CameraError):
        stream.start()
    assert stream.is_running is False


def test_mediapipe_landmarker_runs_on_frame() -> None:
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    with MediaPipePoseLandmarker(running_mode="IMAGE", auto_download_model=True) as landmarker:
        result = landmarker.detect(blank)
        assert isinstance(result.detected, bool)
        assert result.inference_time_ms >= 0.0
        assert result.backend != ""
