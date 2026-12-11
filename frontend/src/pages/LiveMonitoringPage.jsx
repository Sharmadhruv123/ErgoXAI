import React, { useState } from 'react';
import { AlertCircle, Camera, Cpu, Gauge, Play, Square } from 'lucide-react';
import ProbabilityBars from '../components/ProbabilityBars';
import SkeletonPlotCanvas from '../components/SkeletonPlotCanvas';
import { api } from '../services/api';

const MODEL_OPTIONS = [
  { value: 'ann', label: 'ANN (26 Posture Features)' },
  { value: 'knn', label: 'KNN (33 Landmarks)' },
  { value: 'cnn', label: 'CNN (128x128 RGB Frame)' },
  { value: 'rnn', label: 'SimpleRNN (30-Frame Seq)' },
  { value: 'lstm', label: 'LSTM (30-Frame Seq)' },
  { value: 'gru', label: 'GRU (30-Frame Seq)' },
  { value: 'bilstm', label: 'Bi-LSTM (30-Frame Seq)' },
];

export default function LiveMonitoringPage({ liveState, setLiveState }) {
  const [cameraIndex, setCameraIndex] = useState(0);
  const [selectedModel, setSelectedModel] = useState(liveState?.active_model || 'ann');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  const isRunning = Boolean(liveState?.camera_running);

  const handleStart = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.startCamera({ camera_index: Number(cameraIndex), model: selectedModel });
      const latest = await api.getMonitoringLatest();
      setLiveState(latest);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.stopCamera();
      const latest = await api.getMonitoringLatest();
      setLiveState(latest);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleModelChange = async (e) => {
    const val = e.target.value;
    setSelectedModel(val);
    try {
      await api.switchActiveModel(val);
    } catch (err) {
      setError(err.message);
    }
  };

  const alertStatus = liveState?.alert_status;

  return (
    <>
      <div className="card">
        <div className="card-header" style={{ flexWrap: 'wrap' }}>
          <div>
            <div className="card-title">
              <Camera size={18} color="var(--brand-primary)" />
              Live Computer Vision Studio
            </div>
            <div className="card-subtitle">
              Real-time OpenCV webcam capture, 33-point MediaPipe Pose skeleton, and active AI model inference
            </div>
          </div>

          <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
            <select
              className="form-control"
              style={{ width: 220 }}
              value={selectedModel}
              onChange={handleModelChange}
            >
              {MODEL_OPTIONS.map((m) => (
                <option key={m.value} value={m.value}>
                  {m.label}
                </option>
              ))}
            </select>
            <input
              type="number"
              className="form-control mono"
              style={{ width: 80 }}
              min={0}
              max={5}
              value={cameraIndex}
              onChange={(e) => setCameraIndex(e.target.value)}
              title="Webcam Device Index"
            />
            {!isRunning ? (
              <button type="button" className="btn btn-primary" onClick={handleStart} disabled={busy}>
                <Play size={15} /> {busy ? 'Starting...' : 'Start Camera'}
              </button>
            ) : (
              <button type="button" className="btn btn-danger" onClick={handleStop} disabled={busy}>
                <Square size={15} /> Stop Camera
              </button>
            )}
          </div>
        </div>

        {(error || liveState?.error) && (
          <div className="error-banner" style={{ marginBottom: 14 }}>
            <AlertCircle size={18} />
            <span>{error || liveState.error}</span>
          </div>
        )}

        {alertStatus?.active_risk && (
          <div className="warning-banner" style={{ marginBottom: 14 }}>
            Sustained risky posture hold: <strong>{alertStatus.active_risk_label}</strong> (
            <span className="mono">{alertStatus.current_risk_duration_s}s</span>)
          </div>
        )}

        <div className="grid-asymmetric" style={{ alignItems: 'start' }}>
          <div className="video-stage">
            <div className="video-overlay-pills">
              <span className="hud-pill mono">
                <span
                  className="pulse-dot"
                  style={{ color: isRunning ? '#22c55e' : '#94a3b8' }}
                />
                {isRunning ? 'LIVE' : 'STANDBY'}
              </span>
              <span className="hud-pill mono">{liveState?.fps ?? 0} FPS</span>
              <span className="hud-pill mono">{liveState?.landmark_count ?? 0}/33 PTS</span>
            </div>
            <img src={api.streamUrl} alt="Live Webcam Pose Skeleton Stream" />
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div className="card" style={{ background: 'var(--bg-surface-alt)', padding: 16 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span className="stat-label">Active Prediction</span>
                <span
                  className={`badge ${
                    liveState?.risk_level === 'high'
                      ? 'badge-danger'
                      : liveState?.risk_level === 'low'
                        ? 'badge-success'
                        : 'badge-muted'
                  }`}
                >
                  Risk: {liveState?.risk_level || 'unknown'}
                </span>
              </div>
              <div className="stat-value" style={{ color: 'var(--brand-primary)', fontSize: '1.45rem' }}>
                {liveState?.prediction_available
                  ? liveState.display_name
                  : liveState?.pose_detected
                    ? 'Pose Active (Untrained)'
                    : 'Awaiting Body'}
              </div>
              <div style={{ display: 'flex', gap: 16, marginTop: 10, fontSize: '0.82rem' }}>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <Gauge size={14} color="var(--brand-primary)" /> Confidence:{' '}
                  <strong className="mono">
                    {liveState?.confidence !== null && liveState?.confidence !== undefined
                      ? `${(liveState.confidence * 100).toFixed(1)}%`
                      : 'N/A'}
                  </strong>
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <Cpu size={14} color="var(--brand-primary)" /> Pose:{' '}
                  <strong className="mono">{liveState?.inference_time_ms ?? 0} ms</strong>
                </span>
              </div>
              <p className="card-subtitle" style={{ marginTop: 8 }}>
                {liveState?.prediction_message}
              </p>
            </div>

            <SkeletonPlotCanvas
              landmarks={liveState?.landmarks}
              poseDetected={liveState?.pose_detected}
              measurements={liveState?.measurements}
            />

            <div className="card" style={{ padding: 16 }}>
              <div className="form-label" style={{ marginBottom: 10 }}>
                Class Probability Distribution
              </div>
              <ProbabilityBars
                probabilities={liveState?.probabilities}
                predictedClass={liveState?.predicted_class}
                predictionAvailable={liveState?.prediction_available}
              />
            </div>
          </div>
        </div>
      </div>
    </>
  );
}
