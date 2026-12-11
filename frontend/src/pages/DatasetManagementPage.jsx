import React, { useEffect, useState } from 'react';
import { CheckCircle2, Database, Download, Layers, Video } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ChartGradientDefs, EditorialTooltip } from '../components/EditorialChartTheme';
import { api } from '../services/api';

const LABELS = [
  'correct_sitting',
  'slouching',
  'forward_leaning',
  'neck_bending',
  'standing',
  'arm_movement',
];

const RISKY = new Set(['slouching', 'forward_leaning', 'neck_bending']);

export default function DatasetManagementPage() {
  const [stats, setStats] = useState(null);
  const [label, setLabel] = useState('correct_sitting');
  const [subjectId, setSubjectId] = useState('subject_01');
  const [duration, setDuration] = useState(8);
  const [saveVideo, setSaveVideo] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState(null);
  const [error, setError] = useState(null);

  const loadStats = async () => {
    try {
      const res = await api.getDatasetStats();
      setStats(res);
    } catch (err) {
      setError(err.message);
    }
  };

  useEffect(() => {
    loadStats();
  }, []);

  const handleRecord = async (e) => {
    e.preventDefault();
    setBusy(true);
    setMessage(null);
    setError(null);
    try {
      const res = await api.recordDatasetSample({
        label,
        subject_id: subjectId,
        duration_seconds: Number(duration),
        save_video: saveVideo,
      });
      setStats(res.dataset);
      setMessage(
        `Saved ${res.recording.detected_frames}/${res.recording.total_frames} pose-detected frames for '${label}'.`
      );
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handlePrepareSplits = async () => {
    setBusy(true);
    setMessage(null);
    setError(null);
    try {
      const res = await api.prepareDatasetSplits({ group_by: 'recording_id', sequence_length: 30, stride: 5 });
      setStats(res.dataset);
      setMessage(
        `Prepared zero-leakage splits: train=${res.summary.static_splits.train}, val=${res.summary.static_splits.val}, test=${res.summary.static_splits.test} frames.`
      );
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const chartData = Object.entries(stats?.class_distribution || {}).map(([cls, count]) => ({
    key: cls,
    name: cls.replaceAll('_', ' '),
    count,
    risky: RISKY.has(cls),
  }));

  return (
    <>
      <div className="grid-3">
        <div className="card" style={{ padding: 16 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className={`badge ${stats?.total_recordings > 0 ? 'badge-success' : 'badge-blue'}`}>Step 1</span>
            <strong className="display-font">Collect Labeled Clips</strong>
          </div>
          <p className="card-subtitle" style={{ marginTop: 6 }}>
            Record short webcam clips per posture class or map COCO Keypoints / NTU RGB+D via Python adapters.
          </p>
        </div>
        <div className="card" style={{ padding: 16 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className={`badge ${stats?.splits_available ? 'badge-success' : 'badge-muted'}`}>Step 2</span>
            <strong className="display-font">Prepare Zero-Leakage Splits</strong>
          </div>
          <p className="card-subtitle" style={{ marginTop: 6 }}>
            GroupShuffleSplit isolates recordings &amp; subjects across train, validation, and 30-frame windows.
          </p>
        </div>
        <div className="card" style={{ padding: 16 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className="badge badge-muted">Step 3</span>
            <strong className="display-font">Train &amp; Benchmark</strong>
          </div>
          <p className="card-subtitle" style={{ marginTop: 6 }}>
            Head to Model Comparison to train ANN, KNN, CNN, RNN, LSTM, GRU, and Bi-LSTM on real splits.
          </p>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">
                <Video size={17} color="var(--brand-accent)" />
                Custom Webcam Data Collector
              </div>
              <div className="card-subtitle">
                Extracts 33 landmarks, 26 posture features, and 128x128 RGB crops (raw video off by default)
              </div>
            </div>
          </div>

          <form onSubmit={handleRecord} style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div className="form-group">
              <label className="form-label">Select Target Activity / Posture Label</label>
              <div className="chip-grid">
                {LABELS.map((l) => (
                  <button
                    key={l}
                    type="button"
                    className={`choice-chip ${label === l ? 'active' : ''}`}
                    onClick={() => setLabel(l)}
                  >
                    {l.replaceAll('_', ' ')}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid-2">
              <div className="form-group">
                <label className="form-label">Subject ID</label>
                <input
                  className="form-control mono"
                  value={subjectId}
                  onChange={(e) => setSubjectId(e.target.value)}
                  required
                />
              </div>
              <div className="form-group">
                <label className="form-label">Clip Duration (seconds)</label>
                <input
                  type="number"
                  min={2}
                  max={30}
                  className="form-control mono"
                  value={duration}
                  onChange={(e) => setDuration(e.target.value)}
                  required
                />
              </div>
            </div>

            <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.82rem' }}>
              <input
                type="checkbox"
                checked={saveVideo}
                onChange={(e) => setSaveVideo(e.target.checked)}
              />
              Explicitly save raw MP4 clip alongside CSV and resized frames
            </label>

            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
              <button type="submit" className="btn btn-primary" disabled={busy}>
                <Video size={14} /> {busy ? 'Recording...' : 'Record Sample'}
              </button>
              <button type="button" className="btn btn-outline" onClick={handlePrepareSplits} disabled={busy}>
                <Layers size={14} /> Prepare Splits
              </button>
              <a className="btn btn-outline" href={api.datasetExportUrl} download>
                <Download size={14} /> Export CSV
              </a>
            </div>
          </form>

          {message && (
            <div className="badge badge-success" style={{ marginTop: 14, padding: '8px 12px', whiteSpace: 'normal' }}>
              <CheckCircle2 size={14} /> {message}
            </div>
          )}
          {error && (
            <div className="error-banner" style={{ marginTop: 14 }}>
              {error}
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">
                <Database size={17} color="var(--brand-primary)" />
                Dataset Coverage &amp; Class Balance
              </div>
              <div className="card-subtitle">
                Supports Custom Webcam, COCO Keypoints, and NTU RGB+D
              </div>
            </div>
            <span className={`badge ${stats?.splits_available ? 'badge-success' : 'badge-muted'}`}>
              {stats?.splits_available ? 'Splits Ready' : 'Not Split'}
            </span>
          </div>

          <div className="grid-3" style={{ marginBottom: 16 }}>
            <div className="card" style={{ padding: 12, background: 'var(--bg-surface-alt)' }}>
              <div className="stat-label">Total Frames</div>
              <div className="stat-value mono" style={{ fontSize: '1.35rem' }}>{stats?.total_frames ?? 0}</div>
            </div>
            <div className="card" style={{ padding: 12, background: 'var(--bg-surface-alt)' }}>
              <div className="stat-label">Recordings</div>
              <div className="stat-value mono" style={{ fontSize: '1.35rem' }}>{stats?.total_recordings ?? 0}</div>
            </div>
            <div className="card" style={{ padding: 12, background: 'var(--bg-surface-alt)' }}>
              <div className="stat-label">Subjects</div>
              <div className="stat-value mono" style={{ fontSize: '1.35rem' }}>{stats?.total_subjects ?? 0}</div>
            </div>
          </div>

          <div className="chart-stage" style={{ width: '100%', height: 240 }}>
            <ResponsiveContainer>
              <BarChart data={chartData} margin={{ top: 12, right: 10, left: -14, bottom: 0 }}>
                <ChartGradientDefs />
                <CartesianGrid strokeDasharray="2 4" stroke="var(--border-color)" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: 'var(--text-muted)' }} axisLine={false} />
                <YAxis allowDecimals={false} tick={{ fontSize: 10, fill: 'var(--text-muted)' }} axisLine={false} />
                <Tooltip content={<EditorialTooltip unit=" frames" />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                <ReferenceLine
                  y={90}
                  stroke="#34d399"
                  strokeDasharray="4 4"
                  label={{ value: 'TARGET 90+', fill: '#34d399', fontSize: 10, position: 'insideTopRight' }}
                />
                <Bar
                  dataKey="count"
                  name="Frames"
                  background={{ fill: 'rgba(255,255,255,0.03)' }}
                  animationDuration={900}
                >
                  {chartData.map((entry) => (
                    <Cell
                      key={entry.key}
                      fill={entry.risky ? 'url(#gradTerracotta)' : 'url(#gradBlue)'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </>
  );
}
