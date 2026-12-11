# Dataset Preparation Guide

This project supports three dataset sources for ergonomic posture and activity classification across six target classes:

1. `correct_sitting`
2. `slouching`
3. `forward_leaning`
4. `neck_bending`
5. `standing`
6. `arm_movement`

---

## Important Note on External Datasets (COCO & NTU RGB+D)

Neither **COCO Keypoints** nor **NTU RGB+D** provides these exact ergonomic labels automatically:

- **COCO Keypoints** provides 17 2D person keypoints for general human pose detection, without posture-risk categories.
- **NTU RGB+D** provides 25 3D skeleton joints for 60/120 daily action classes. Only a few actions partially overlap with our categories (e.g., sitting, standing, hand/arm movement), while fine-grained ergonomic states (`slouching`, `forward_leaning`, `neck_bending`) are not standard NTU classes.

Therefore, `backend/datasets/external_adapters.py` requires an **explicit label mapping** (`label_map.json` for COCO, or an action-code map for NTU RGB+D), and **Custom Webcam Recordings** are the primary ground-truth source for ergonomic postures.

---

## 1. Custom Webcam Data Collection (Recommended)

Record short labeled clips (5–15 seconds each) across different sitting positions, camera distances, and subjects:

```powershell
# Example: record 10 seconds of slouching for subject_01
.venv\Scripts\python.exe -m backend.datasets.collector --label slouching --subject subject_01 --duration 10
```

Tips for clean training data:
- Record at least **3 separate clips per class** (ideally across 2+ subjects or distinct sessions) so train/validation/test splits have zero recording leakage.
- Raw MP4 video is **not** saved by default (only resized `128x128` RGB frames for CNN training and structured CSV landmark/feature rows). Pass `--save-video` only if you explicitly want video saved.
- You can also record and label samples directly from the **Dataset Management** page in the React dashboard.

---

## 2. Importing COCO Keypoints (Optional)

1. Download COCO `person_keypoints_train2017.json` (and images if training CNN) into `dataset/raw/coco/`.
2. Create a `label_map.json` mapping annotation IDs or image IDs to our 6 classes:
   ```json
   {
     "1001": "standing",
     "1002": "correct_sitting"
   }
   ```
3. Convert via Python:
   ```python
   from pathlib import Path
   from backend.datasets.external_adapters import convert_coco_keypoints_to_csv

   convert_coco_keypoints_to_csv(
       annotations_json=Path("dataset/raw/coco/person_keypoints_train2017.json"),
       label_map_json=Path("dataset/raw/coco/label_map.json"),
       images_dir=Path("dataset/raw/coco/train2017"),
       output_csv=Path("dataset/processed/coco_ergonomic.csv"),
   )
   ```

---

## 3. Importing NTU RGB+D Skeletons (Optional)

1. Place `.skeleton` files under `dataset/raw/ntu_rgbd/`.
2. Map selected NTU action codes explicitly:
   ```python
   from pathlib import Path
   from backend.datasets.external_adapters import convert_ntu_directory_to_csv

   convert_ntu_directory_to_csv(
       ntu_dir=Path("dataset/raw/ntu_rgbd"),
       action_label_map={"A008": "correct_sitting", "A009": "standing", "A023": "arm_movement"},
       output_csv=Path("dataset/processed/ntu_ergonomic.csv"),
   )
   ```

---

## 4. Generating Leakage-Free Train / Val / Test Splits

Run the preprocessor to aggregate all CSVs and build group-isolated splits (`recording_id` or `subject_id` separation) for both static models (ANN, KNN, CNN) and temporal models (RNN, LSTM, GRU, Bi-LSTM):

```powershell
.venv\Scripts\python.exe -m backend.datasets.preprocessor --group-by recording_id --seq-len 30 --stride 5
```

Outputs generated in `dataset/splits/`:
- `static_train.csv`, `static_val.csv`, `static_test.csv`
- `temporal_splits.npz` (sliding windows `(N, T, 26)` built strictly inside single recordings)
