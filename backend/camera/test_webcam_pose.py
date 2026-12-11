"""
Phase 1 Webcam & MediaPipe Pose Landmarker Verification Script.

Usage:
    # Live webcam window with 33-point skeleton overlay (press 'q' or ESC to stop):
    python -m backend.camera.test_webcam_pose

    # Live webcam test for N frames and print landmark verification:
    python -m backend.camera.test_webcam_pose --max-frames 60

    # Headless verification (tests MediaPipe initialization, error handling,
    # and probes webcam without opening a GUI window):
    python -m backend.camera.test_webcam_pose --headless
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np

from backend.camera.pose_landmarker import MediaPipePoseLandmarker, PoseLandmarkerError
from backend.camera.webcam_stream import CameraError, WebcamPosePipeline
from backend.utils.config import CameraConfig, MEDIAPIPE_LANDMARK_NAMES, ensure_project_directories
from backend.utils.logger import get_logger

logger = get_logger(__name__)


def verify_error_handling() -> bool:
    """Verify that invalid camera index raises CameraError cleanly."""
    bad_config = CameraConfig(camera_index=99)
    pipeline = WebcamPosePipeline(config=bad_config, auto_download_model=False)
    try:
        pipeline.start()
    except CameraError as exc:
        logger.info("Verified CameraError handling on invalid index 99: %s", exc)
        return True
    finally:
        pipeline.close()

    logger.error("Expected CameraError for invalid camera index 99, but none was raised.")
    return False


def run_headless_check(camera_index: int = 0) -> int:
    """
    Run automated Phase 1 checks suitable for headless / CI verification:
    1. Ensure project directories exist.
    2. Initialize MediaPipePoseLandmarker (IMAGE & VIDEO modes).
    3. Verify invalid camera index error handling.
    4. Run inference on a synthetic frame and verify schema/drawing.
    5. Probe physical webcam availability (if present, capture 15 frames and verify).
    """
    ensure_project_directories()

    logger.info("Step 1/4: Initializing MediaPipePoseLandmarker...")
    with MediaPipePoseLandmarker(running_mode="IMAGE", auto_download_model=True) as landmarker:
        logger.info("Active backend: %s", landmarker.backend_name)
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        result = landmarker.detect(blank)
        logger.info(
            "Synthetic blank frame check -> detected=%s, inference=%.2f ms",
            result.detected,
            result.inference_time_ms,
        )
        drawn = landmarker.draw_skeleton(blank, result)
        assert drawn.shape == blank.shape

    logger.info("Step 2/4: Verifying camera error handling...")
    if not verify_error_handling():
        return 1

    logger.info("Step 3/4: Probing webcam index %d...", camera_index)
    config = CameraConfig(camera_index=camera_index)
    pipeline = WebcamPosePipeline(config=config, auto_download_model=True)
    try:
        pipeline.start()
    except CameraError as exc:
        logger.warning("Webcam probe did not open physical camera: %s", exc)
        logger.info("MediaPipe Pose Landmarker & error handling passed; physical webcam not accessible in this session.")
        pipeline.close()
        return 0

    logger.info("Step 4/4: Capturing 15 live webcam frames...")
    detected_frames = 0
    try:
        for i in range(15):
            pkt = pipeline.process_next_frame()
            if pkt.pose_result.detected:
                detected_frames += 1
                assert len(pkt.pose_result.landmarks) == 33
                if i == 0 or detected_frames == 1:
                    sample = pkt.pose_result.landmarks[0]
                    logger.info(
                        "Sample landmark [0:%s]: x=%.4f, y=%.4f, z=%.4f, vis=%.4f",
                        sample.name,
                        sample.x,
                        sample.y,
                        sample.z,
                        sample.visibility,
                    )
        logger.info(
            "Live probe complete: 15 frames captured, pose detected in %d/15 frames, last FPS=%.1f",
            detected_frames,
            pkt.fps,
        )
    finally:
        pipeline.close()

    return 0


def run_live_preview(
    camera_index: int = 0,
    max_frames: int = 0,
    draw_indices: bool = False,
) -> int:
    """Open live OpenCV window showing 33-point skeleton overlay and FPS."""
    ensure_project_directories()
    config = CameraConfig(camera_index=camera_index)

    try:
        pipeline = WebcamPosePipeline(config=config, auto_download_model=True)
    except PoseLandmarkerError as exc:
        logger.error("Failed to initialize PoseLandmarker: %s", exc)
        return 1

    window_name = "Phase 1 - MediaPipe 33-Point Pose Landmarker"
    try:
        pipeline.start()
        logger.info("Live webcam stream started. Press 'q' or ESC in the video window to stop.")
        printed_summary = False

        while pipeline.is_running:
            packet = pipeline.process_next_frame(draw_indices=draw_indices)

            if packet.pose_result.detected and not printed_summary:
                assert len(packet.pose_result.landmarks) == len(MEDIAPIPE_LANDMARK_NAMES) == 33
                nose = packet.pose_result.landmarks[0]
                l_sh = packet.pose_result.landmarks[11]
                r_sh = packet.pose_result.landmarks[12]
                logger.info(
                    "Verified all 33 landmarks! Nose=(%.3f, %.3f, vis=%.2f) | "
                    "L_Shoulder=(%.3f, %.3f) | R_Shoulder=(%.3f, %.3f)",
                    nose.x, nose.y, nose.visibility,
                    l_sh.x, l_sh.y,
                    r_sh.x, r_sh.y,
                )
                printed_summary = True

            cv2.imshow(window_name, packet.annotated_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # 'q' or ESC
                logger.info("Stop requested by user.")
                break

            if max_frames > 0 and packet.frame_number >= max_frames:
                logger.info("Reached max_frames=%d. Stopping.", max_frames)
                break

        return 0
    except CameraError as exc:
        logger.error("Camera error: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C).")
        return 0
    finally:
        pipeline.close()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 Webcam & MediaPipe Pose Landmarker Test")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = run until quit)")
    parser.add_argument("--indices", action="store_true", help="Draw landmark indices 0..32 on joints")
    parser.add_argument("--headless", action="store_true", help="Run automated headless check without GUI window")
    args = parser.parse_args()

    if args.headless:
        return run_headless_check(camera_index=args.camera)
    return run_live_preview(
        camera_index=args.camera,
        max_frames=args.max_frames,
        draw_indices=args.indices,
    )


if __name__ == "__main__":
    sys.exit(main())
