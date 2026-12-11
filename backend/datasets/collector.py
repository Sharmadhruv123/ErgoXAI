"""
Custom Webcam Dataset Collector (Phase 3).

Supports explicitly user-controlled recording of short labeled clips from the webcam:
1. Captures frames (only when user explicitly starts recording).
2. Optionally saves raw/cropped MP4 video and 128x128 RGB frame images (for CNN training).
3. Runs MediaPipe Pose Landmarker to extract 33 landmarks.
4. Runs PostureFeatureExtractor to compute all 26 normalized posture/motion features.
5. Saves structured per-recording CSVs and updates the custom recordings manifest.

Usage (CLI):
    python -m backend.datasets.collector --label slouching --subject subj_01 --duration 10
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from backend.camera.pose_landmarker import MediaPipePoseLandmarker
from backend.camera.webcam_stream import CameraError, WebcamStream
from backend.datasets.dataset_schema import (
    CNN_IMAGE_SIZE,
    STATIC_CSV_COLUMNS,
    get_custom_manifest_csv,
    validate_activity_label,
)
from backend.features.posture_features import PostureFeatureExtractor
from backend.utils.config import (
    ACTIVITY_CLASSES,
    CameraConfig,
    DATASET_CUSTOM_DIR,
    ensure_project_directories,
)
from backend.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RecordingSummary:
    recording_id: str
    subject_id: str
    label: str
    total_frames: int
    detected_frames: int
    csv_path: str
    frames_dir: str
    video_path: str | None
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "recording_id": self.recording_id,
            "subject_id": self.subject_id,
            "label": self.label,
            "total_frames": self.total_frames,
            "detected_frames": self.detected_frames,
            "csv_path": self.csv_path,
            "frames_dir": self.frames_dir,
            "video_path": self.video_path,
            "created_at": self.created_at,
        }


class CustomDatasetCollector:
    """
    Collects labeled posture/activity clips from live frames or saved video files,
    extracting MediaPipe landmarks, posture features, and CNN training frames.
    """

    def __init__(
        self,
        custom_dir: Path = DATASET_CUSTOM_DIR,
        camera_config: CameraConfig | None = None,
    ) -> None:
        self.custom_dir = custom_dir
        self.camera_config = camera_config or CameraConfig()
        self.custom_dir.mkdir(parents=True, exist_ok=True)

    def record_from_webcam(
        self,
        label: str,
        subject_id: str = "subject_01",
        duration_seconds: float = 10.0,
        save_video: bool = False,
        show_preview: bool = True,
        camera_index: int | None = None,
    ) -> RecordingSummary:
        """
        Record a short labeled session directly from the webcam.

        Raw MP4 video is NOT saved unless `save_video=True` (privacy-first default).
        """
        valid_label = validate_activity_label(label)
        cfg = (
            CameraConfig(
                camera_index=camera_index,
                width=self.camera_config.width,
                height=self.camera_config.height,
                fps=self.camera_config.fps,
                pose_model_variant=self.camera_config.pose_model_variant,
            )
            if camera_index is not None
            else self.camera_config
        )

        recording_id = f"rec_{valid_label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        rec_dir = self.custom_dir / valid_label / recording_id
        frames_dir = rec_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        csv_path = rec_dir / f"{recording_id}.csv"
        video_path = rec_dir / f"{recording_id}.mp4" if save_video else None

        webcam = WebcamStream(cfg)
        landmarker = MediaPipePoseLandmarker(config=cfg, running_mode="VIDEO")
        extractor = PostureFeatureExtractor()
        writer: cv2.VideoWriter | None = None

        rows: list[dict[str, Any]] = []
        total_frames = 0
        detected_frames = 0
        start_time = time.perf_counter()

        try:
            webcam.start()
            if save_video and video_path is not None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(video_path),
                    fourcc,
                    float(cfg.fps),
                    (cfg.width, cfg.height),
                )

            while (time.perf_counter() - start_time) < duration_seconds:
                frame = webcam.read_frame()
                frame = cv2.flip(frame, 1)
                if writer is not None:
                    writer.write(frame)

                elapsed_s = time.perf_counter() - start_time
                pose_res = landmarker.detect(frame, timestamp_ms=int(elapsed_s * 1000) + 1)
                total_frames += 1

                if pose_res.detected:
                    detected_frames += 1
                    meas = extractor.extract(pose_res.landmarks, timestamp_s=elapsed_s)
                    frame_file = frames_dir / f"frame_{total_frames:05d}.jpg"
                    resized = cv2.resize(frame, CNN_IMAGE_SIZE, interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(frame_file), resized)

                    rows.append(
                        self._build_row(
                            recording_id=recording_id,
                            subject_id=subject_id,
                            source="custom_webcam",
                            label=valid_label,
                            frame_index=total_frames,
                            timestamp_s=elapsed_s,
                            image_path=str(frame_file),
                            measurements=meas.to_dict(),
                            landmarks=pose_res.to_flat_vector(),
                        )
                    )

                if show_preview:
                    vis = landmarker.draw_skeleton(frame, pose_res)
                    remaining = max(0.0, duration_seconds - elapsed_s)
                    cv2.putText(
                        vis,
                        f"REC [{valid_label}] {remaining:.1f}s | Frames: {detected_frames}",
                        (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 80, 255),
                        2,
                    )
                    cv2.imshow("Dataset Collector (Press 'q' to stop)", vis)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break
        finally:
            webcam.stop()
            landmarker.close()
            if writer is not None:
                writer.release()
            if show_preview:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass

        self._write_recording_csv(csv_path, rows)
        summary = RecordingSummary(
            recording_id=recording_id,
            subject_id=subject_id,
            label=valid_label,
            total_frames=total_frames,
            detected_frames=detected_frames,
            csv_path=str(csv_path),
            frames_dir=str(frames_dir),
            video_path=str(video_path) if video_path is not None else None,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._append_manifest(summary)
        logger.info(
            "Recorded %s (%s): %d/%d pose-detected frames saved to %s",
            recording_id,
            valid_label,
            detected_frames,
            total_frames,
            csv_path,
        )
        return summary

    def ingest_frame_sequence(
        self,
        frames_bgr: list[np.ndarray],
        label: str,
        subject_id: str = "subject_01",
        fps: float = 15.0,
        source: str = "custom_webcam_web",
    ) -> RecordingSummary:
        """
        Process a list of captured BGR frames (e.g. from the React web collector)
        into labeled landmarks, posture features, CNN images, and manifest entries.
        """
        valid_label = validate_activity_label(label)
        if not frames_bgr:
            raise ValueError("Cannot ingest an empty frame sequence.")

        recording_id = f"rec_{valid_label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        rec_dir = self.custom_dir / valid_label / recording_id
        frames_dir = rec_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        csv_path = rec_dir / f"{recording_id}.csv"

        landmarker = MediaPipePoseLandmarker(config=self.camera_config, running_mode="VIDEO")
        extractor = PostureFeatureExtractor()
        rows: list[dict[str, Any]] = []
        detected_frames = 0

        try:
            dt = 1.0 / max(fps, 1.0)
            for idx, frame in enumerate(frames_bgr):
                ts_s = idx * dt
                pose_res = landmarker.detect(frame, timestamp_ms=int(ts_s * 1000) + 1)
                if pose_res.detected:
                    detected_frames += 1
                    meas = extractor.extract(pose_res.landmarks, timestamp_s=ts_s)
                    frame_file = frames_dir / f"frame_{idx + 1:05d}.jpg"
                    resized = cv2.resize(frame, CNN_IMAGE_SIZE, interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(frame_file), resized)
                    rows.append(
                        self._build_row(
                            recording_id=recording_id,
                            subject_id=subject_id,
                            source=source,
                            label=valid_label,
                            frame_index=idx + 1,
                            timestamp_s=ts_s,
                            image_path=str(frame_file),
                            measurements=meas.to_dict(),
                            landmarks=pose_res.to_flat_vector(),
                        )
                    )
        finally:
            landmarker.close()

        self._write_recording_csv(csv_path, rows)
        summary = RecordingSummary(
            recording_id=recording_id,
            subject_id=subject_id,
            label=valid_label,
            total_frames=len(frames_bgr),
            detected_frames=detected_frames,
            csv_path=str(csv_path),
            frames_dir=str(frames_dir),
            video_path=None,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._append_manifest(summary)
        return summary

    def ingest_video_file(
        self,
        video_path: Path,
        label: str,
        subject_id: str = "subject_video",
        source: str = "custom_video",
        frame_step: int = 1,
    ) -> RecordingSummary:
        """Extract frames, landmarks, and posture features from an existing video file."""
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        valid_label = validate_activity_label(label)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise CameraError(f"Failed to open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames: list[np.ndarray] = []
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % max(1, frame_step) == 0:
                    frames.append(frame)
                idx += 1
        finally:
            cap.release()

        return self.ingest_frame_sequence(
            frames_bgr=frames,
            label=valid_label,
            subject_id=subject_id,
            fps=fps / max(1, frame_step),
            source=source,
        )

    @staticmethod
    def _build_row(
        recording_id: str,
        subject_id: str,
        source: str,
        label: str,
        frame_index: int,
        timestamp_s: float,
        image_path: str,
        measurements: dict[str, float],
        landmarks: np.ndarray,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "sample_id": f"{recording_id}_f{frame_index:05d}",
            "recording_id": recording_id,
            "subject_id": subject_id,
            "source": source,
            "label": label,
            "frame_index": frame_index,
            "timestamp_s": round(timestamp_s, 4),
            "image_path": image_path,
        }
        row.update(measurements)
        # Append 132 landmark columns in deterministic order
        lm_cols = STATIC_CSV_COLUMNS[len(row):]
        for col_name, val in zip(lm_cols, landmarks.tolist()):
            row[col_name] = round(float(val), 6)
        return row

    @staticmethod
    def _write_recording_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
        df = pd.DataFrame(rows, columns=list(STATIC_CSV_COLUMNS))
        df.to_csv(csv_path, index=False)

    def _append_manifest(self, summary: RecordingSummary) -> None:
        manifest_path = get_custom_manifest_csv(self.custom_dir)
        file_exists = manifest_path.exists()
        fieldnames = list(summary.to_dict().keys())
        with manifest_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(summary.to_dict())


def main() -> int:
    parser = argparse.ArgumentParser(description="Record labeled ergonomic posture data from webcam")
    parser.add_argument("--label", required=True, choices=list(ACTIVITY_CLASSES), help="Activity label")
    parser.add_argument("--subject", default="subject_01", help="Subject identifier for split isolation")
    parser.add_argument("--duration", type=float, default=10.0, help="Recording duration in seconds")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--save-video", action="store_true", help="Also save raw MP4 clip (off by default)")
    parser.add_argument("--no-preview", action="store_true", help="Disable OpenCV preview window")
    args = parser.parse_args()

    ensure_project_directories()
    collector = CustomDatasetCollector()
    summary = collector.record_from_webcam(
        label=args.label,
        subject_id=args.subject,
        duration_seconds=args.duration,
        save_video=args.save_video,
        show_preview=not args.no_preview,
        camera_index=args.camera,
    )
    print(f"Saved {summary.detected_frames}/{summary.total_frames} frames -> {summary.csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
