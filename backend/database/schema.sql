-- Explainable AI Ergonomic Risk Analysis System - MySQL Schema
-- All timestamps use UTC DATETIME(3) for millisecond resolution.
-- Raw webcam videos are never stored here; only structured measurements and metadata.

CREATE DATABASE IF NOT EXISTS ergonomic_ai_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE ergonomic_ai_db;

CREATE TABLE IF NOT EXISTS users (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  username VARCHAR(64) NOT NULL UNIQUE,
  role VARCHAR(32) NOT NULL DEFAULT 'researcher',
  created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3)
);

CREATE TABLE IF NOT EXISTS detection_history (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  session_id VARCHAR(64) NOT NULL,
  pose_detected BOOLEAN NOT NULL,
  fps DOUBLE NOT NULL DEFAULT 0.0,
  inference_time_ms DOUBLE NOT NULL DEFAULT 0.0,
  predicted_class VARCHAR(64) NULL,
  confidence DOUBLE NULL,
  model_used VARCHAR(32) NULL,
  risk_level VARCHAR(16) NOT NULL DEFAULT 'unknown',
  created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  INDEX idx_det_created (created_at),
  INDEX idx_det_class (predicted_class)
);

CREATE TABLE IF NOT EXISTS posture_measurements (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  detection_id BIGINT NULL,
  neck_inclination_deg DOUBLE NOT NULL,
  torso_inclination_deg DOUBLE NOT NULL,
  shoulder_alignment_diff DOUBLE NOT NULL,
  shoulder_roll_deg DOUBLE NOT NULL,
  hip_alignment_diff DOUBLE NOT NULL,
  body_symmetry_score DOUBLE NOT NULL,
  head_to_shoulder_v_dist DOUBLE NOT NULL,
  head_to_shoulder_h_dist DOUBLE NOT NULL,
  wrist_velocity DOUBLE NOT NULL,
  upper_body_velocity DOUBLE NOT NULL,
  measurements_json JSON NOT NULL,
  created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  CONSTRAINT fk_meas_detection
    FOREIGN KEY (detection_id) REFERENCES detection_history(id)
    ON DELETE SET NULL,
  INDEX idx_meas_created (created_at)
);

CREATE TABLE IF NOT EXISTS activity_predictions (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  detection_id BIGINT NULL,
  model_key VARCHAR(32) NOT NULL,
  experiment_type VARCHAR(16) NOT NULL,
  predicted_class VARCHAR(64) NOT NULL,
  confidence DOUBLE NOT NULL,
  probabilities_json JSON NOT NULL,
  created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  CONSTRAINT fk_pred_detection
    FOREIGN KEY (detection_id) REFERENCES detection_history(id)
    ON DELETE SET NULL,
  INDEX idx_pred_model (model_key),
  INDEX idx_pred_created (created_at)
);

CREATE TABLE IF NOT EXISTS alerts (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  posture_label VARCHAR(64) NOT NULL,
  severity VARCHAR(16) NOT NULL,
  duration_seconds DOUBLE NOT NULL,
  confidence DOUBLE NULL,
  model_used VARCHAR(32) NULL,
  message VARCHAR(255) NOT NULL,
  acknowledged BOOLEAN NOT NULL DEFAULT FALSE,
  created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  INDEX idx_alerts_created (created_at),
  INDEX idx_alerts_posture (posture_label)
);

CREATE TABLE IF NOT EXISTS model_metrics (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  model_key VARCHAR(32) NOT NULL,
  experiment_type VARCHAR(16) NOT NULL,
  status VARCHAR(32) NOT NULL,
  test_samples INT NOT NULL DEFAULT 0,
  accuracy DOUBLE NULL,
  precision_macro DOUBLE NULL,
  recall_macro DOUBLE NULL,
  f1_macro DOUBLE NULL,
  inference_time_ms DOUBLE NULL,
  fps_capacity DOUBLE NULL,
  memory_usage_mb DOUBLE NULL,
  confusion_matrix_json JSON NULL,
  evaluated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  INDEX idx_metrics_model (model_key, evaluated_at)
);

CREATE TABLE IF NOT EXISTS dataset_records (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  recording_id VARCHAR(96) NOT NULL UNIQUE,
  subject_id VARCHAR(64) NOT NULL,
  source VARCHAR(32) NOT NULL,
  label VARCHAR(64) NOT NULL,
  total_frames INT NOT NULL,
  detected_frames INT NOT NULL,
  csv_path VARCHAR(512) NOT NULL,
  created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  INDEX idx_ds_label (label)
);
