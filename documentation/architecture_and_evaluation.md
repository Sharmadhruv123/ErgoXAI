# System Architecture & Experimental Design

## 1. High-Level Architecture

```
[Laptop Webcam (OpenCV)]
          │
          ▼
[MediaPipe Pose Landmarker (33 landmarks: x, y, z, visibility)]
          │
          ├──► [PostureFeatureExtractor (26 normalized features)]
          │         ├──► ANN (MLP) ────────────► LIME & SHAP
          │         ├──► Temporal Buffer (30x26) ► RNN / LSTM / GRU / Bi-LSTM
          │         └──► PostureAlertEngine ───► MySQL (`alerts`) & Socket.IO
          │
          ├──► [Normalized 33 Landmarks (132)] ──► KNN (K-tuned)
          │
          └──► [128x128 RGB Frame] ──────────────► CNN ──► Grad-CAM Heatmap
```

## 2. Two Consistent Experimental Protocols

1. **Static Posture Experiment** (`static_train.csv`, `static_val.csv`, `static_test.csv`):
   - **ANN**: 26 engineered kinematic/geometric posture features (`StandardScaler` fit strictly on `train`).
   - **KNN**: 132 translation-centered & shoulder-scaled landmarks, tuned across `K ∈ {1, 3, 5, 7, 9, 11, 15}` on `val`.
   - **CNN**: `128x128` RGB frames with `GlobalAveragePooling2D` and `gradcam_target_conv`.
2. **Temporal Activity Experiment** (`temporal_splits.npz`, shape `(N, 30, 26)`):
   - Windows are generated strictly inside single `recording_id` boundaries so no frame overlaps across train, val, and test splits.
   - Compares **SimpleRNN**, **LSTM**, **GRU** (`reset_after=True` reset/update gates), and **Bi-LSTM** (forward + backward sequence processing) using macro/weighted Precision, Recall, F1, Accuracy, Confusion Matrix, Latency (ms), FPS capacity, and Memory (MB).

## 3. 16 GB RAM & CPU Optimizations (Windows)

- MediaPipe `pose_landmarker_lite.task` with explicit `Delegate.CPU` and `640x480` capture.
- Lightweight neural architectures (~5K–120K parameters) with `EarlyStopping` and `ReduceLROnPlateau`.
- `128x128` downsampled CNN crops instead of full HD tensors.
- `SAVE_RAW_VIDEO_BY_DEFAULT=false` privacy & storage default.
- Throttled MySQL persistence (`~1 Hz` for telemetry, immediate for alerts).
