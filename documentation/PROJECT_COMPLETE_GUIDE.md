# Explainable AI-Based Real-Time Human Behaviour and Ergonomic Risk Analysis System Using Deep Learning

**Complete Technical Documentation: Architecture, Modules, Functions, Workflows & Usage Guide**

> **Disclaimer:** All geometric posture measurements, AI predictions, and ergonomic risk alerts in this project are computer-vision approximations intended solely for **ergonomic awareness and educational demonstration**. They are **not** intended for medical or clinical diagnosis.

---

## 1. System Overview & End-to-End Working

The system captures live video from a local Windows webcam, extracts **33 full-body landmarks** with **MediaPipe Pose Landmarker**, engineers **26 scale-normalized geometric and temporal features**, classifies **6 ergonomic posture/activity categories** using **7 machine learning & deep learning models**, explains *why* predictions were made using **LIME, SHAP, and Grad-CAM**, tracks sustained risky postures via a **temporal-smoothing Alert Engine**, persists telemetry to **MySQL 8.0**, and streams everything in real time to a **React + Vite** dashboard over **REST + Socket.IO + MJPEG**.

### Target Categories (6 Classes)

| Class Key | Display Name | Ergonomic Risk Level | Primary Detection Signals |
|---|---|---|---|
| `correct_sitting` | Correct Sitting | `low` | Upright neck & torso angles, aligned shoulders, low wrist velocity |
| `standing` | Standing | `low` | Extended hip-to-knee vertical ratio, upright torso |
| `arm_movement` | Arm Movement | `low` | Elevated shoulder/elbow angles and high `wrist_velocity` |
| `slouching` | Slouching | `high` | Rounded upper-back drop, reduced `head_to_shoulder_v_dist`, curved torso |
| `forward_leaning` | Forward Leaning | `high` | Elevated `torso_inclination_deg` and positive `torso_forward_lean_z` |
| `neck_bending` | Neck Bending | `high` | Elevated `neck_inclination_deg` and positive `head_z_forward_norm` |

### High-Level Data Flow

```text
[Laptop Webcam (OpenCV, 640x480 @ 30 FPS)]
        │
        ▼
[MediaPipePoseLandmarker] ──► 33 normalized landmarks (x, y, z, visibility)
        │
        ├──► [PostureFeatureExtractor] ──► 26 scale-invariant posture & velocity features
        │         ├──► ANN (MLP) ──────────────────► Tabular LIME & SHAP Explanations
        │         ├──► 30-Frame Buffer (30×26) ────► SimpleRNN / LSTM / GRU / Bi-LSTM
        │         └──► PostureAlertEngine ─────────► Sustained Hold Alerts & MySQL (`alerts`)
        │
        ├──► [Normalized 132-dim Landmarks] ───────► KNN (Validation-Tuned K)
        │
        └──► [128×128 Resized RGB Frame] ──────────► CNN (`gradcam_target_conv`) ──► Grad-CAM Heatmap
```

---

## 2. Project Directory Structure

```text
d:\AI_ML\
├── .env / .env.example                 # Local environment & MySQL configuration
├── .gitignore                          # Excludes .venv, node_modules, .env, trained binaries
├── README.md                           # Quick-start guide
├── backend/
│   ├── __init__.py                     # Sets workspace-local KERAS_HOME, MPLCONFIGDIR, TF_CPP_MIN_LOG_LEVEL
│   ├── app.py                          # Flask + Flask-SocketIO entrypoint (`create_app`)
│   ├── requirements.txt                # Python 3.11 dependencies
│   ├── camera/
│   │   ├── pose_landmarker.py          # MediaPipe Tasks PoseLandmarker + 33-pt skeleton renderer
│   │   ├── webcam_stream.py            # Thread-safe OpenCV capture, FPSCounter, WebcamPosePipeline
│   │   └── test_webcam_pose.py         # Phase 1 standalone live & --headless verification
│   ├── features/
│   │   └── posture_features.py         # PostureFeatureExtractor (26 kinematic & motion features)
│   ├── datasets/
│   │   ├── dataset_schema.py           # Canonical 166-column CSV schema & split paths
│   │   ├── collector.py                # CustomDatasetCollector (webcam, video, or frame sequence)
│   │   ├── external_adapters.py        # COCO 17-keypoint & NTU RGB+D 25-joint adapters
│   │   └── preprocessor.py             # Leakage-free GroupShuffleSplit & 30-frame window builder
│   ├── models/
│   │   ├── base.py                     # Split loaders, landmark normalizer, Keras callbacks
│   │   ├── temporal_base.py            # Shared TemporalSequenceClassifier base class
│   │   ├── evaluation.py               # Unified metrics, confusion matrix, latency, FPS, memory
│   │   ├── train_all.py                # Static + Temporal experiment orchestrator
│   │   ├── ann/model.py                # Model A: Artificial Neural Network (26 posture features)
│   │   ├── knn/model.py                # Model B: K-Nearest Neighbors (132 normalized landmarks)
│   │   ├── cnn/model.py                # Model C: Convolutional Neural Network (128x128 RGB)
│   │   ├── rnn/model.py                # Model D: SimpleRNN (30-frame sequence)
│   │   ├── lstm/model.py               # Model E: LSTM (30-frame sequence)
│   │   ├── gru/model.py                # Model F: GRU with reset/update gates (30-frame sequence)
│   │   └── bilstm/model.py             # Model G: Bidirectional LSTM (30-frame sequence)
│   ├── explainability/
│   │   ├── lime_explainer.py           # TabularLIMEExplainer (ANN only)
│   │   ├── shap_explainer.py           # TabularSHAPExplainer (ANN only)
│   │   ├── gradcam.py                  # CNNGradCAMExplainer (CNN only)
│   │   └── xai_service.py              # ExplainabilityService orchestrator
│   ├── services/
│   │   ├── alert_engine.py             # PostureAlertEngine (smoothing, hold timer, cooldown)
│   │   ├── monitoring_service.py       # Live capture thread, model inference, MJPEG & WS emission
│   │   └── reporting_service.py        # CSV, Markdown, and JSON report builder
│   ├── database/
│   │   ├── schema.sql                  # MySQL 8.0 DDL for 7 relational tables
│   │   └── mysql_manager.py            # MySQLManager (auto-init, health check, logging, queries)
│   ├── routes/
│   │   └── api.py                      # Flask Blueprint (`/api/*`)
│   ├── utils/
│   │   ├── config.py                   # Paths, label constants, CameraConfig, AlertConfig
│   │   └── logger.py                   # Structured console logger
│   └── tests/                          # Pytest suite (21 tests across all phases)
├── frontend/
│   ├── index.html                      # Google Fonts (Barlow Condensed, Inter, JetBrains Mono)
│   ├── package.json                    # React 18, Vite 5, Recharts, Lucide React, Socket.IO client
│   ├── vite.config.js                  # Proxies `/api` and `/socket.io` to 127.0.0.1:5000
│   └── src/
│       ├── App.jsx                     # Main shell, theme persistence, live health badges
│       ├── index.css                   # Matte-charcoal editorial & light theme CSS
│       ├── services/api.js             # REST API client wrapper
│       ├── hooks/useLiveMonitoring.js  # Socket.IO `live_update` & `alert_triggered` hook
│       ├── components/                 # Sidebar, StatCard, ConfusionMatrix, SkeletonPlotCanvas, ProbabilityBars, EditorialChartTheme
│       └── pages/                      # All 8 dashboard pages
├── dataset/                            # raw/, processed/, custom/, splits/
├── trained_models/                     # Saved .keras, .joblib, metadata JSONs, mediapipe .task
├── outputs/                            # evaluation_results.json
├── notebooks/                          # experiment_walkthrough.ipynb
└── documentation/                      # Technical documentation files
```

---

## 3. Detailed Module-by-Module Functionality

### 3.1 Configuration & Environment Isolation
- **[backend/\_\_init\_\_.py](file:///d:/AI_ML/backend/__init__.py)**: Sets `KERAS_HOME`, `MPLCONFIGDIR`, and `TF_CPP_MIN_LOG_LEVEL=2` inside `.cache/` in the project root so Keras/Matplotlib caches stay self-contained inside the workspace.
- **[backend/utils/config.py](file:///d:/AI_ML/backend/utils/config.py)**:
  - Loads `.env` via `python-dotenv` (`override=False`).
  - Defines canonical constants: `ACTIVITY_CLASSES`, `CLASS_DISPLAY_NAMES`, `RISKY_POSTURES`, `POSTURE_RISK_LEVELS`, `MEDIAPIPE_LANDMARK_NAMES` (all 33 landmark names in exact index order `0..32`).
  - Provides immutable dataclasses `CameraConfig` and `AlertConfig`, plus `ensure_project_directories()`.
- **[backend/utils/logger.py](file:///d:/AI_ML/backend/utils/logger.py)**: `get_logger(name)` creates a formatted stdout logger (`timestamp | level | module | message`).

---

### 3.2 Camera & MediaPipe Pose Estimation
- **[backend/camera/pose_landmarker.py](file:///d:/AI_ML/backend/camera/pose_landmarker.py)**:
  - **`ensure_pose_task_model(variant='lite', auto_download=True)`**: Locates or downloads Google's `pose_landmarker_{lite,full,heavy}.task` into `trained_models/mediapipe/`.
  - **`MediaPipePoseLandmarker`**:
    - Uses the official MediaPipe Tasks `PoseLandmarker` API (`num_poses=1`, `Delegate.CPU`, `model_asset_buffer`) in either `VIDEO` or `IMAGE` mode, with an automatic fallback to `mp.solutions.pose.Pose` if offline without a `.task` bundle.
    - **`detect(frame_bgr, timestamp_ms=None)`**: Converts BGR to RGB, enforces strictly monotonic `timestamp_ms`, and returns a `PoseDetectionResult` containing 33 `BodyLandmark` objects (`index`, `name`, `x`, `y`, `z`, `visibility`), active backend string, and inference time in milliseconds.
    - **`PoseDetectionResult.to_flat_vector()`**: Outputs a 132-element `float32` vector (`33 × [x, y, z, visibility]`).
    - **`draw_skeleton(frame_bgr, pose_result, visibility_threshold=0.35, draw_indices=False)`**: Draws all 33 keypoints and `POSE_SKELETON_CONNECTIONS` onto a copy of the frame.
- **[backend/camera/webcam_stream.py](file:///d:/AI_ML/backend/camera/webcam_stream.py)**:
  - **`WebcamStream`**: Thread-safe OpenCV wrapper preferring `cv2.CAP_DSHOW` on Windows (faster startup, avoids MSMF hangs) with default backend fallback. Validates frame readability on `start()`, raises `CameraError` on missing/busy devices, and releases hardware cleanly on `stop()`.
  - **`FPSCounter`**: Sliding-window FPS calculator over the last 30 frame timestamps.
  - **`WebcamPosePipeline`**: Combines `WebcamStream` + `MediaPipePoseLandmarker` + `FPSCounter`, mirrors frames horizontally, overlays a live FPS/status HUD, and returns `FramePacket` objects.

---

### 3.3 Posture Feature Engineering (26 Features)
- **[backend/features/posture_features.py](file:///d:/AI_ML/backend/features/posture_features.py)**:
  - **`PostureFeatureExtractor(history_window=15)`**: Stateful, camera-distance-invariant extractor normalizing coordinates by `shoulder_width` and `torso_height`. Call `reset()` when switching clips/subjects.
  - **`extract(landmarks, timestamp_s)`** returns `PostureMeasurements` (convert via `.to_dict()` or `.to_vector()`):
    1. **Head Position & Displacement (5)**: `head_x_offset_norm`, `head_y_offset_norm`, `head_z_forward_norm`, `head_to_shoulder_v_dist`, `head_to_shoulder_h_dist`.
    2. **Neck Alignment (2)**: `neck_inclination_deg` (3D-projected ear-midpoint to shoulder-midpoint angle vs upward vertical), `neck_lateral_tilt_deg`.
    3. **Shoulders & Upper Limbs (6)**: `shoulder_alignment_diff`, `shoulder_roll_deg`, `left_shoulder_angle_deg`, `right_shoulder_angle_deg`, `left_elbow_angle_deg`, `right_elbow_angle_deg`.
    4. **Torso, Hips & Sitting/Standing Cue (5)**: `torso_inclination_deg`, `torso_forward_lean_z`, `hip_alignment_diff`, `hip_roll_deg`, `hip_knee_vertical_ratio`.
    5. **Symmetry & Scale Context (3)**: `body_symmetry_score` in `[0, 1]`, `torso_height_norm`, `shoulder_width_norm`.
    6. **Movement Velocity & Temporal Change (5)**: `wrist_velocity`, `upper_body_velocity`, `neck_inclination_delta`, `torso_inclination_delta`, `posture_variability_std` (rolling standard deviation over `history_window`).
  - Full mathematical formulas are documented in [posture_features.md](file:///d:/AI_ML/documentation/posture_features.md).

---

### 3.4 Dataset Collection, External Adapters & Leakage-Free Preprocessing
- **[backend/datasets/dataset_schema.py](file:///d:/AI_ML/backend/datasets/dataset_schema.py)**: Defines the 166-column `STATIC_CSV_COLUMNS` layout (`8` metadata + `26` posture features + `132` landmarks), `CNN_IMAGE_SIZE=(128, 128)`, `DEFAULT_SEQUENCE_LENGTH=30`, `DEFAULT_SEQUENCE_STRIDE=5`, and `DatasetNotReadyError`.
- **[backend/datasets/collector.py](file:///d:/AI_ML/backend/datasets/collector.py)**:
  - **`CustomDatasetCollector`**:
    - `record_from_webcam(label, subject_id, duration_seconds, save_video=False)`: Records live frames, saves resized `128x128` RGB crops for CNN training, extracts 33 landmarks & 26 posture features, writes a per-recording CSV under `dataset/custom/<label>/<recording_id>/`, and appends to `recordings_manifest.csv`. Raw `.mp4` video is **not** saved unless `save_video=True`.
    - `ingest_frame_sequence(...)` & `ingest_video_file(...)`: Support processing pre-captured frame lists or existing video clips.
- **[backend/datasets/external_adapters.py](file:///d:/AI_ML/backend/datasets/external_adapters.py)**:
  - **`convert_coco_keypoints_to_csv(annotations_json, label_map_json, ...)`**: Maps COCO 17-keypoint annotations onto the 33-landmark layout and computes all 26 posture features. Requires an explicit `label_map_json` because COCO has no ergonomic labels.
  - **`parse_ntu_skeleton_file(skeleton_path)`** & **`convert_ntu_directory_to_csv(ntu_dir, action_label_map, ...)`**: Parses NTU RGB+D 25-joint `.skeleton` files, flips Y-axis to image convention, and maps only explicitly specified NTU action codes (e.g. `A009` → `standing`, `A023` → `arm_movement`).
- **[backend/datasets/preprocessor.py](file:///d:/AI_ML/backend/datasets/preprocessor.py)**:
  - **`collect_all_record_csvs()`**: Aggregates all CSVs in `dataset/custom/` and `dataset/processed/` into `master_posture_dataset.csv`.
  - **`build_group_splits(df, group_col='recording_id')`**: Uses `GroupShuffleSplit` so frames from the same `recording_id` (or `subject_id`) **never** leak across `train`, `val`, and `test`.
  - **`build_sequence_windows(df, sequence_length=30, stride=5)`**: Builds `(N, 30, 26)` temporal tensors strictly inside single `recording_id` boundaries.
  - **`prepare_all_splits()`**: Outputs `static_{train,val,test}.csv` and `temporal_splits.npz` into `dataset/splits/`.
  - **`get_dataset_statistics()`**: Returns live counts (`total_frames`, `total_recordings`, `total_subjects`, `class_distribution`, `splits_available`).

> **Important Dataset Best Practice (Avoiding Empty Test Classes):**  
> Because `GroupShuffleSplit` isolates entire recordings to prevent frame leakage, recording only 1 clip per class (6 clips total) places 4 classes in `train`, 1 in `val`, and 1 unseen class in `test`. To evaluate all 6 classes fairly in `test`, record **at least 3 separate clips per class (18+ clips total)** across distinct sessions or subjects before running `prepare_all_splits()`.

---

### 3.5 AI Models & Evaluation Pipeline (7 Architectures, 2 Experiments)

All models share [evaluation.py](file:///d:/AI_ML/backend/models/evaluation.py), which computes **Accuracy**, **Macro & Weighted Precision / Recall / F1-Score**, **6×6 Confusion Matrix**, **Per-Class Report**, **Mean Inference Latency (ms)**, **FPS Capacity**, **Process Memory (MB)**, and **Artifact Size (KB)**, saving real outputs to `outputs/evaluation_results.json`. Any untrained model is reported strictly as `"Not evaluated"`.

#### Experiment 1: Static Posture Classification (`static_{train,val,test}.csv`)
1. **ANN — [backend/models/ann/model.py](file:///d:/AI_ML/backend/models/ann/model.py) (`ANNPostureClassifier`)**:
   - **Input**: 26 engineered features (`StandardScaler` fit strictly on `train`).
   - **Architecture**: `Dense(64, relu) → BatchNormalization → Dropout(0.25) → Dense(32, relu) → Dropout(0.20) → Dense(6, softmax)`.
   - **Artifacts**: `ann_model.keras`, `ann_scaler.joblib`, `ann_background_raw.npy` (for SHAP/LIME), `ann_metadata.json`.
2. **KNN — [backend/models/knn/model.py](file:///d:/AI_ML/backend/models/knn/model.py) (`KNNLandmarkClassifier`)**:
   - **Input**: 132 landmark coordinates normalized via `normalize_landmark_matrix()` (centered on hip midpoint and scaled by shoulder width).
   - **Training**: Tunes `n_neighbors ∈ {1, 3, 5, 7, 9, 11, 15}` and `weights ∈ {'uniform', 'distance'}` on the validation split; logs `k_tuning_curve`.
   - **Artifacts**: `knn_pipeline.joblib`, `knn_metadata.json`.
3. **CNN — [backend/models/cnn/model.py](file:///d:/AI_ML/backend/models/cnn/model.py) (`CNNPostureClassifier`)**:
   - **Input**: `128×128×3` RGB frame crops scaled to `[0, 1]`.
   - **Architecture**: `Conv2D(16) → BN → MaxPool → Conv2D(32) → BN → MaxPool → Conv2D(64, name='gradcam_target_conv') → GlobalAveragePooling2D → Dropout(0.30) → Dense(64, relu) → Dense(6, softmax)`.
   - **Artifacts**: `cnn_model.keras`, `cnn_metadata.json`.

#### Experiment 2: Temporal Activity Classification (`temporal_splits.npz`, `(N, 30, 26)`)
All four temporal models inherit from **`TemporalSequenceClassifier`** in [temporal_base.py](file:///d:/AI_ML/backend/models/temporal_base.py), which fits `StandardScaler` on flattened training sequences and evaluates identically on `X_test`:
4. **SimpleRNN** ([rnn/model.py](file:///d:/AI_ML/backend/models/rnn/model.py)): `SimpleRNN(64, return_sequences=True) → Dropout(0.25) → SimpleRNN(32) → Dense(32) → Dense(6)`.
5. **LSTM** ([lstm/model.py](file:///d:/AI_ML/backend/models/lstm/model.py)): `LSTM(64, return_sequences=True) → Dropout(0.25) → LSTM(32) → Dense(32) → Dense(6)`.
6. **GRU** ([gru/model.py](file:///d:/AI_ML/backend/models/gru/model.py)): `GRU(64, reset_after=True, return_sequences=True) → Dropout(0.25) → GRU(32, reset_after=True) → Dense(32) → Dense(6)`.
7. **Bi-LSTM** ([bilstm/model.py](file:///d:/AI_ML/backend/models/bilstm/model.py)): `Bidirectional(LSTM(48, return_sequences=True)) → Dropout(0.25) → Bidirectional(LSTM(24)) → Dense(32) → Dense(6)`.

Orchestration script: [train_all.py](file:///d:/AI_ML/backend/models/train_all.py) (`run_experiments(experiment='all'|'static'|'temporal')`).

---

### 3.6 Explainable AI (XAI) Engine
- **[backend/explainability/lime_explainer.py](file:///d:/AI_ML/backend/explainability/lime_explainer.py) (`TabularLIMEExplainer`)**:
  - Uses `LimeTabularExplainer` over the 26 posture features and real ANN training background (`ann_background_raw.npy`).
  - Returns discretized feature rules, positive/negative weights (`supports` vs `opposes`), and a generated natural-language summary.
  - Raises `IncompatibleExplainerError` if applied to non-tabular models (e.g. `cnn`, `lstm`).
- **[backend/explainability/shap_explainer.py](file:///d:/AI_ML/backend/explainability/shap_explainer.py) (`TabularSHAPExplainer`)**:
  - Uses `shap.KernelExplainer(ann.predict_proba, background)` to compute exact Shapley attributions per feature, sorted by absolute importance alongside `base_value` and positive/negative directions.
- **[backend/explainability/gradcam.py](file:///d:/AI_ML/backend/explainability/gradcam.py) (`CNNGradCAMExplainer`)**:
  - Uses `tf.GradientTape()` against the CNN's `gradcam_target_conv` layer, global-average-pools class gradients, builds a normalized `COLORMAP_JET` heatmap, blends it onto the original webcam frame (`overlay_image` + `heatmap_image` as Base64 JPEGs), and computes regional attention scores (`upper_head_neck`, `middle_shoulders_torso`, `lower_hips_arms`).
- **[backend/explainability/xai_service.py](file:///d:/AI_ML/backend/explainability/xai_service.py) (`ExplainabilityService`)**: Coordinates all three explainers via `explain_all()` and returns structured availability statuses if a model is not yet trained.

---

### 3.7 Real-Time Monitoring, Alert Engine & Reporting Services
- **[backend/services/alert_engine.py](file:///d:/AI_ML/backend/services/alert_engine.py) (`PostureAlertEngine`)**:
  - Applies a sliding-window majority vote (`smoothing_window=5`) so single noisy frames do not trigger warnings.
  - Tracks continuous risky posture hold duration (`slouching`, `forward_leaning`, `neck_bending`) above `confidence_threshold` (default `0.65`).
  - Emits an alert only when `duration >= sustained_seconds` (default `5.0s`) and `(now - last_alert) >= cooldown_seconds` (default `15.0s`).
  - Assigns `medium` severity at `>= sustained_seconds` and `high` severity at `>= 2 * sustained_seconds`.
- **[backend/services/monitoring_service.py](file:///d:/AI_ML/backend/services/monitoring_service.py) (`MonitoringService`)**:
  - Runs the background webcam capture loop (`_capture_loop`), computes 33 landmarks + 26 features, buffers 30 frames for temporal models (`rnn`, `lstm`, `gru`, `bilstm`), runs live inference using the active model, evaluates `PostureAlertEngine`, encodes annotated MJPEG frames, emits Socket.IO `live_update` (every 3 frames) and `alert_triggered` events, and logs telemetry to MySQL (~1 Hz).
  - Returns explicit `"prediction_available": False` (never fake predictions) if the selected model is untrained or a temporal model is still buffering 30 frames.
- **[backend/services/reporting_service.py](file:///d:/AI_ML/backend/services/reporting_service.py)**: Assembles session stats, dataset stats, real model evaluations, and alert history into JSON, CSV (`export_report_csv`), and Markdown (`export_report_markdown`).

---

### 3.8 MySQL Database Layer
- **[backend/database/schema.sql](file:///d:/AI_ML/backend/database/schema.sql)** & **[backend/database/mysql_manager.py](file:///d:/AI_ML/backend/database/mysql_manager.py)**:
  - Connects via `.env` credentials (`MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE`), auto-creates `ergonomic_ai_db`, and initializes 7 tables:
    1. `users`: Optional user metadata (`username`, `role`).
    2. `detection_history`: `session_id`, `pose_detected`, `fps`, `inference_time_ms`, `predicted_class`, `confidence`, `model_used`, `risk_level`, `created_at`.
    3. `posture_measurements`: Foreign key to `detection_history`, key numeric columns + full `measurements_json`.
    4. `activity_predictions`: Model key, experiment type, predicted class, confidence, `probabilities_json`.
    5. `alerts`: `posture_label`, `severity`, `duration_seconds`, `confidence`, `model_used`, `message`, `acknowledged`, `created_at`.
    6. `model_metrics`: Historical evaluation snapshots (`accuracy`, `precision_macro`, `recall_macro`, `f1_macro`, `inference_time_ms`, `fps_capacity`, `memory_usage_mb`, `confusion_matrix_json`).
    7. `dataset_records`: Metadata for recorded/imported clips (`recording_id`, `subject_id`, `source`, `label`, `total_frames`, `detected_frames`, `csv_path`).
  - Gracefully degrades to in-session ring buffers if MySQL is unreachable, reporting exact connection status in `/api/health`.

---

## 4. Flask REST API & WebSocket Reference

Defined in [backend/routes/api.py](file:///d:/AI_ML/backend/routes/api.py) and [backend/app.py](file:///d:/AI_ML/backend/app.py):

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Returns backend status, MySQL connection state, trained model flags, and dataset readiness |
| `POST` | `/api/camera/start` | Starts webcam monitoring (`camera_index`, `model`) |
| `POST` | `/api/camera/stop` | Stops webcam capture and releases device |
| `GET` | `/api/camera/status` | Returns latest live detection state |
| `GET` | `/api/camera/stream` | `multipart/x-mixed-replace` MJPEG video stream with 33-point skeleton & HUD |
| `POST` | `/api/monitoring/model` | Switches active inference model (`ann|knn|cnn|rnn|lstm|gru|bilstm`) |
| `GET` | `/api/monitoring/latest` | Polls latest landmark, measurement, prediction, and alert status JSON |
| `POST` | `/api/features/extract` | Extracts 26 features from submitted 33 landmarks |
| `POST` | `/api/predict` | Runs single-shot prediction on submitted or latest live input |
| `POST` | `/api/xai/explain` | Runs LIME, SHAP, and/or Grad-CAM on latest live frame or submitted data |
| `GET` | `/api/dashboard/stats` | Returns session detections, class counts, warnings, evaluations, and dataset stats |
| `GET` | `/api/posture/history` | Fetches recent posture measurements (MySQL first, session fallback) |
| `GET` | `/api/alerts` | Returns alert history and active threshold config |
| `PUT` | `/api/alerts/config` | Updates `sustained_seconds`, `cooldown_seconds`, `confidence_threshold` |
| `GET` | `/api/models/comparison` | Returns evaluation metrics and confusion matrices for all 7 models |
| `POST` | `/api/models/train` | Trains `static`, `temporal`, or `all` models on prepared splits and logs to MySQL |
| `GET` | `/api/dataset/stats` | Returns dataset counts, sources, and split status |
| `POST` | `/api/dataset/record` | Records a labeled webcam clip (`label`, `subject_id`, `duration_seconds`, `save_video`) |
| `POST` | `/api/dataset/prepare` | Runs `prepare_all_splits()` (`group_by`, `sequence_length`, `stride`) |
| `GET` | `/api/dataset/export` | Downloads `master_posture_dataset.csv` |
| `GET` | `/api/reports/summary` | Returns full JSON performance & ergonomic summary |
| `GET` | `/api/reports/export` | Downloads report as `csv`, `markdown`, or `json` (`?format=...`) |

**Socket.IO Events (`/socket.io`):**
- `live_update`: Pushes real-time FPS, 33 landmarks, 26 posture measurements, predictions, and risk timers to the React UI.
- `alert_triggered`: Pushes immediate toast/badge notifications when a sustained posture alert fires.

---

## 5. React + Vite Frontend Architecture

Designed with a matte-charcoal (`#242428`) architectural hairline-grid theme (plus an **Editorial Light** toggle), **Barlow Condensed** uppercase display typography, **Inter** body text, **JetBrains Mono** tabular numbers, custom SVG gradient/radar charts ([EditorialChartTheme.jsx](file:///d:/AI_ML/frontend/src/components/EditorialChartTheme.jsx)), live 33-point SVG wireframe ([SkeletonPlotCanvas.jsx](file:///d:/AI_ML/frontend/src/components/SkeletonPlotCanvas.jsx)), and animated class-probability bars ([ProbabilityBars.jsx](file:///d:/AI_ML/frontend/src/components/ProbabilityBars.jsx)).

| Page | Component | Functionality |
|---|---|---|
| **Dashboard** | [DashboardPage.jsx](file:///d:/AI_ML/frontend/src/pages/DashboardPage.jsx) | Hero status banner, `Models X/7` stamp badge, 4 KPI cards, Bars/Radar distribution switcher, model readiness table, and recent alerts |
| **Live Monitoring** | [LiveMonitoringPage.jsx](file:///d:/AI_ML/frontend/src/pages/LiveMonitoringPage.jsx) | Live MJPEG stream with floating FPS/PTS HUD pills, model switcher, Start/Stop camera controls, live SVG wireframe, and probability bars |
| **Posture Analysis** | [PostureAnalysisPage.jsx](file:///d:/AI_ML/frontend/src/pages/PostureAnalysisPage.jsx) | Multi-series `AreaChart` (Neck °, Torso °, Symmetry %) with `NECK 22°` threshold line, 5-axis Live Kinematic Radar, risk cards, and 4 grouped metric tables |
| **Explainable AI** | [ExplainableAIPage.jsx](file:///d:/AI_ML/frontend/src/pages/ExplainableAIPage.jsx) | Method tabs (`All`, `LIME`, `SHAP`, `Grad-CAM`), diverging attribution bars, side-by-side Grad-CAM overlay/heatmap, and regional attention bars |
| **Model Comparison** | [ModelComparisonPage.jsx](file:///d:/AI_ML/frontend/src/pages/ModelComparisonPage.jsx) | Experiment tabs (`All`, `Static`, `Temporal`), Train buttons, metrics table, Accuracy/F1 Bars, Multi-Metric Radar, Latency AreaChart, and Confusion Matrices |
| **Dataset Management** | [DatasetManagementPage.jsx](file:///d:/AI_ML/frontend/src/pages/DatasetManagementPage.jsx) | 3-step workflow guide, clickable posture label chips, webcam clip recorder, zero-leakage split generator, CSV export, and class-balance chart |
| **Alert History** | [AlertHistoryPage.jsx](file:///d:/AI_ML/frontend/src/pages/AlertHistoryPage.jsx) | High/Medium severity KPIs, live threshold configuration form, and timestamped alert table |
| **Reports** | [ReportsPage.jsx](file:///d:/AI_ML/frontend/src/pages/ReportsPage.jsx) | Live session & dataset preview cards plus one-click CSV, Markdown, and JSON report downloads |

---

## 6. Setup, Execution & Testing Workflow

### 6.1 Environment & Installation
```powershell
cd d:\AI_ML

# 1. Python 3.11 environment via uv
uv venv --python 3.11 .venv
uv pip install --python d:\AI_ML\.venv\Scripts\python.exe -r backend\requirements.txt

# 2. Frontend dependencies
cd d:\AI_ML\frontend
npm install

# 3. Configure .env (set your local MySQL password)
Copy-Item d:\AI_ML\.env.example d:\AI_ML\.env
```

### 6.2 Running the Full Application
Start two PowerShell terminals:
```powershell
# Terminal 1 — Flask + Socket.IO Backend (http://127.0.0.1:5000)
cd d:\AI_ML
.venv\Scripts\python.exe -m backend.app
```
```powershell
# Terminal 2 — React + Vite Frontend (http://localhost:5173)
cd d:\AI_ML\frontend
npm run dev
```
Open **http://localhost:5173/** in Chrome or Edge.

### 6.3 CLI Utilities & Automated Tests
```powershell
cd d:\AI_ML

# Phase 1 standalone live webcam + 33-point skeleton test
.venv\Scripts\python.exe -m backend.camera.test_webcam_pose

# Record custom samples via CLI (repeat >= 3 clips per class for balanced splits)
.venv\Scripts\python.exe -m backend.datasets.collector --label slouching --subject subj_01 --duration 10

# Prepare leakage-free static & temporal splits
.venv\Scripts\python.exe -m backend.datasets.preprocessor --group-by recording_id --seq-len 30 --stride 5

# Train & evaluate all 7 models
.venv\Scripts\python.exe -m backend.models.train_all --experiment all

# Run full pytest suite (21 tests across Phases 1-8)
.venv\Scripts\python.exe -m pytest backend\tests -v
```
