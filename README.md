# Explainable AI-Based Real-Time Human Behaviour and Ergonomic Risk Analysis System Using Deep Learning

A full-stack, locally executable computer-vision and deep-learning application built with **MediaPipe Pose Landmarker**, **TensorFlow/Keras**, **Scikit-learn**, **SHAP / LIME / Grad-CAM**, **Flask + Socket.IO**, **MySQL**, and **React + Vite**.

> **Disclaimer:** This system is designed exclusively for **ergonomic awareness and educational demonstration**. Geometric posture measurements and risk alerts are computer-vision approximations and **not** medical or clinical diagnoses.

---

## 1. Key Capabilities

- **Real-Time 33-Point Pose Estimation:** MediaPipe Pose Landmarker (`lite` CPU delegate) + OpenCV webcam stream with skeleton overlay, landmark `(x, y, z, visibility)` extraction, FPS tracking, and graceful camera error handling.
- **26 Engineered Posture & Motion Features:** Scale-normalized head offsets, neck inclination, lateral neck tilt, shoulder alignment & roll, shoulder/elbow angles, torso inclination, hip alignment, body symmetry, wrist velocity, upper-body velocity, and temporal posture variability.
- **Six Target Posture / Activity Classes:**
  `correct_sitting`, `slouching`, `forward_leaning`, `neck_bending`, `standing`, `arm_movement`
- **Seven Trainable AI Models across Two Consistent Experiments:**
  - **Static Posture Classification:** ANN (`26` features), KNN (`132` normalized landmarks with `K` tuning), CNN (`128x128` RGB frames).
  - **Temporal Activity Classification:** SimpleRNN, LSTM, GRU (reset & update gates), and Bi-LSTM over 30-frame feature windows.
- **Explainable AI (XAI) with Model-Type Guards:**
  - **LIME** & **SHAP** (`KernelExplainer`) for tabular ANN predictions.
  - **Grad-CAM** (`gradcam_target_conv`) spatial heatmaps overlaid on webcam frames for CNN predictions.
- **Sustained Posture Alert Engine:** Temporal smoothing over a sliding window (no single-frame false alarms), configurable hold duration, cooldown anti-spam, and severity levels.
- **Modern React + Vite Dashboard:** Light/Dark themes, blue & white branding, 8 interactive pages (`Dashboard`, `Live Monitoring`, `Posture Analysis`, `Explainable AI`, `Model Comparison`, `Dataset Management`, `Alert History`, `Reports`).

---

## 2. Prerequisites (Windows, 16 GB RAM)

- **Python 3.11** (provisioned via `uv` in `.venv`)
- **Node.js 18+ / npm** (tested with Node `v22.17.1`, npm `10.9.2`)
- **MySQL Server 8.0** (optional for basic inference; required for persistent database logging)
- **Built-in or USB Webcam**

---

## 3. Installation Commands

### A. Backend (Python 3.11 via `uv`)
```powershell
cd d:\AI_ML

# If uv is not installed yet:
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
$env:PATH = "$HOME\.local\bin;" + $env:PATH

# Create Python 3.11 virtual environment & install dependencies
uv venv --python 3.11 .venv
uv pip install --python d:\AI_ML\.venv\Scripts\python.exe -r backend\requirements.txt
```

### B. Environment & MySQL Configuration
1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Edit `.env` with your local MySQL credentials (`MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE`).
3. Ensure the Windows MySQL service is running. On startup, `backend/app.py` executes `backend/database/schema.sql` automatically to create `ergonomic_ai_db` and all tables.

### C. Frontend (React + Vite)
```powershell
cd d:\AI_ML\frontend
npm install
```

---

## 4. Running the Application Step by Step

### Step 1: Test Webcam & 33-Point MediaPipe Pose Landmarker (Phase 1)
```powershell
cd d:\AI_ML
# Interactive live webcam window (press 'q' or ESC to quit):
.venv\Scripts\python.exe -m backend.camera.test_webcam_pose

# Automated headless diagnostic check:
.venv\Scripts\python.exe -m backend.camera.test_webcam_pose --headless
```

### Step 2: Collect Labeled Data & Prepare Leakage-Free Splits (Phase 3)
See [`documentation/dataset_preparation.md`](documentation/dataset_preparation.md) for COCO Keypoints & NTU RGB+D adapters, or record custom webcam clips:
```powershell
.venv\Scripts\python.exe -m backend.datasets.collector --label correct_sitting --subject subj_01 --duration 10
.venv\Scripts\python.exe -m backend.datasets.collector --label slouching --subject subj_01 --duration 10
# Repeat across all 6 classes (>=3 recordings total, ideally across 2+ subjects), then split:
.venv\Scripts\python.exe -m backend.datasets.preprocessor --group-by recording_id --seq-len 30 --stride 5
```

### Step 3: Train & Evaluate All 7 Models (Phases 4 & 5)
```powershell
# Train static + temporal experiments on consistent splits:
.venv\Scripts\python.exe -m backend.models.train_all --experiment all

# Or train an individual model:
.venv\Scripts\python.exe -m backend.models.ann.model
.venv\Scripts\python.exe -m backend.models.knn.model
.venv\Scripts\python.exe -m backend.models.cnn.model
.venv\Scripts\python.exe -m backend.models.rnn.model
.venv\Scripts\python.exe -m backend.models.lstm.model
.venv\Scripts\python.exe -m backend.models.gru.model
.venv\Scripts\python.exe -m backend.models.bilstm.model
```
Real evaluation metrics and confusion matrices are saved to `outputs/evaluation_results.json`. Untrained models remain marked as `"Not evaluated"`.

### Step 4: Start the Full-Stack Dashboard (Phases 7 & 8)
Terminal 1 (Flask + Socket.IO API on port `5000`):
```powershell
cd d:\AI_ML
.venv\Scripts\python.exe -m backend.app
```
Terminal 2 (React + Vite UI on port `5173`):
```powershell
cd d:\AI_ML\frontend
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## 5. Running Automated Tests

```powershell
cd d:\AI_ML
.venv\Scripts\python.exe -m pytest backend\tests -v
```
