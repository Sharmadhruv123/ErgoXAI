import React, { useEffect, useState } from 'react';
import { Activity, AlertTriangle, ArrowRight, CheckCircle2, Cpu, RefreshCw, Sparkles } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ChartGradientDefs, EditorialTooltip } from '../components/EditorialChartTheme';
import StatCard from '../components/StatCard';
import { api } from '../services/api';

const RISKY = new Set(['slouching', 'forward_leaning', 'neck_bending']);

export default function DashboardPage({ liveState, onNavigate }) {
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [chartMode, setChartMode] = useState('bars');

  const loadStats = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getDashboardStats();
      setStats(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadStats();
  }, []);

  const postureStats = stats?.posture_statistics || {};
  const chartData = Object.entries(postureStats).map(([key, count]) => ({
    key,
    name: key.replaceAll('_', ' '),
    count,
    risky: RISKY.has(key),
  }));

  const evalList = Object.values(stats?.model_availability || {});
  const trainedCount = evalList.filter(Boolean).length;
  const modelPerfRows = Object.values(stats?.model_evaluations || {});

  const currentActivity = liveState?.display_name || stats?.current_activity || 'Standby';
  const currentRisk = liveState?.risk_level || stats?.current_risk_level || 'unknown';
  const riskTone = currentRisk === 'high' ? 'danger' : currentRisk === 'low' ? 'success' : 'muted';

  return (
    <>
      <div className="hero-banner">
        <div>
          <h1 className="hero-title">
            Real-Time Posture.<br />
            Explainable Deep Learning.
          </h1>
          <div className="editorial-dash" />
          <p className="hero-desc">
            33-point MediaPipe Pose kinematics paired with ANN, KNN, CNN, RNN, LSTM, GRU &amp; Bi-LSTM
            models, SHAP/LIME/Grad-CAM transparency, and sustained ergonomic risk alerts.
          </p>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 18, flexWrap: 'wrap' }}>
          <div className="stamp-ring" title="Trained Models Ready">
            <span className="stamp-ring-label">Models</span>
            <span className="stamp-ring-val mono">{trainedCount}/7</span>
          </div>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => onNavigate && onNavigate('live')}
            >
              Start Live Studio <ArrowRight size={14} />
            </button>
            <button
              type="button"
              className="btn btn-outline"
              onClick={() => onNavigate && onNavigate('xai')}
            >
              <Sparkles size={14} /> Inspect XAI
            </button>
          </div>
        </div>
      </div>

      <div className="grid-4">
        <StatCard
          title="Session Detections"
          value={stats ? stats.total_detections : '—'}
          subtitle="Pose-tracked frames"
          icon={Activity}
          badgeText={liveState?.camera_running ? 'Streaming' : 'Standby'}
          badgeTone={liveState?.camera_running ? 'success' : 'muted'}
          monoValue
        />
        <StatCard
          title="Current Posture"
          value={currentActivity}
          subtitle={`Engine: ${(liveState?.active_model || stats?.active_model || 'ann').toUpperCase()}`}
          icon={CheckCircle2}
          badgeText={`Risk: ${currentRisk}`}
          badgeTone={riskTone}
        />
        <StatCard
          title="Ergonomic Alerts"
          value={stats?.recent_warnings?.length ?? 0}
          subtitle="Sustained hold warnings"
          icon={AlertTriangle}
          badgeTone={(stats?.recent_warnings?.length || 0) > 0 ? 'warning' : 'success'}
          badgeText={(stats?.recent_warnings?.length || 0) > 0 ? 'Attention' : 'Nominal'}
          monoValue
        />
        <StatCard
          title="Dataset Status"
          value={stats?.dataset?.ready ? `${stats.dataset.total_frames}` : '0'}
          subtitle={stats?.dataset?.ready ? `${stats.dataset.total_recordings} clips` : 'Frames collected'}
          icon={Cpu}
          badgeText={stats?.dataset?.splits_available ? 'Splits Ready' : 'Setup Needed'}
          badgeTone={stats?.dataset?.splits_available ? 'blue' : 'muted'}
          monoValue
        />
      </div>

      {error && <div className="error-banner">Failed to load dashboard statistics: {error}</div>}

      <div className="grid-asymmetric">
        <div className="card">
          <div className="card-header" style={{ flexWrap: 'wrap' }}>
            <div>
              <div className="card-title">Posture Class Distribution</div>
              <div className="card-subtitle">Animated gradient breakdown across safe and risky classes</div>
            </div>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
              <div className="tab-strip">
                <button
                  type="button"
                  className={`tab-btn ${chartMode === 'bars' ? 'active' : ''}`}
                  onClick={() => setChartMode('bars')}
                >
                  Bars
                </button>
                <button
                  type="button"
                  className={`tab-btn ${chartMode === 'radar' ? 'active' : ''}`}
                  onClick={() => setChartMode('radar')}
                >
                  Radar
                </button>
              </div>
              <button type="button" className="btn btn-outline" onClick={loadStats} disabled={loading}>
                <RefreshCw size={13} /> Refresh
              </button>
            </div>
          </div>

          {chartData.every((d) => d.count === 0) ? (
            <div className="empty-state">
              No classified frames recorded in this session yet. Start Live Monitoring with a trained model to populate distribution charts.
            </div>
          ) : (
            <div className="chart-stage" style={{ width: '100%', height: 290 }}>
              <ResponsiveContainer>
                {chartMode === 'bars' ? (
                  <BarChart data={chartData} margin={{ top: 10, right: 10, left: -12, bottom: 0 }}>
                    <ChartGradientDefs />
                    <CartesianGrid strokeDasharray="2 4" stroke="var(--border-color)" vertical={false} />
                    <XAxis dataKey="name" tick={{ fontSize: 10, fill: 'var(--text-muted)' }} axisLine={false} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: 'var(--text-muted)' }} axisLine={false} />
                    <Tooltip content={<EditorialTooltip unit=" frames" />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                    <Bar
                      dataKey="count"
                      name="Detections"
                      background={{ fill: 'rgba(255,255,255,0.03)' }}
                      animationDuration={900}
                      animationEasing="ease-out"
                    >
                      {chartData.map((entry) => (
                        <Cell
                          key={entry.key}
                          fill={entry.risky ? 'url(#gradTerracotta)' : 'url(#gradBlue)'}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                ) : (
                  <RadarChart data={chartData}>
                    <ChartGradientDefs />
                    <PolarGrid stroke="var(--border-color)" />
                    <PolarAngleAxis dataKey="name" tick={{ fontSize: 10, fill: 'var(--text-secondary)' }} />
                    <PolarRadiusAxis tick={{ fontSize: 10, fill: 'var(--text-muted)' }} />
                    <Tooltip content={<EditorialTooltip unit=" frames" />} />
                    <Radar
                      name="Detections"
                      dataKey="count"
                      stroke="#d95d48"
                      strokeWidth={2}
                      fill="#d95d48"
                      fillOpacity={0.28}
                      animationDuration={900}
                    />
                  </RadarChart>
                )}
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">Model Readiness Matrix</div>
              <div className="card-subtitle">Evaluated test metrics (untrained marked honestly)</div>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Scope</th>
                  <th>Status</th>
                  <th>Acc</th>
                </tr>
              </thead>
              <tbody>
                {modelPerfRows.map((m) => (
                  <tr key={m.model_key}>
                    <td style={{ fontWeight: 600 }}>{m.display_name}</td>
                    <td style={{ color: 'var(--text-muted)' }}>{m.experiment}</td>
                    <td>
                      <span className={`badge ${m.status === 'Evaluated' ? 'badge-success' : 'badge-muted'}`}>
                        {m.status}
                      </span>
                    </td>
                    <td className="mono">
                      {m.accuracy !== null ? `${(m.accuracy * 100).toFixed(1)}%` : 'Not evaluated'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Recent Ergonomic Warnings</div>
            <div className="card-subtitle">Smoothed sustained-duration alerts from MySQL / session log</div>
          </div>
        </div>
        {!stats?.recent_warnings?.length ? (
          <div className="empty-state">No sustained posture warnings triggered yet.</div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Posture</th>
                  <th>Hold Duration</th>
                  <th>Severity</th>
                  <th>Message</th>
                </tr>
              </thead>
              <tbody>
                {stats.recent_warnings.slice(0, 6).map((w, idx) => (
                  <tr key={w.id || idx}>
                    <td className="mono">{new Date(w.timestamp).toLocaleString()}</td>
                    <td style={{ fontWeight: 600 }}>{w.display_name || w.posture_label}</td>
                    <td className="mono">{Number(w.duration_seconds).toFixed(1)}s</td>
                    <td>
                      <span className={`badge ${w.severity === 'high' ? 'badge-danger' : 'badge-warning'}`}>
                        {w.severity}
                      </span>
                    </td>
                    <td>{w.message}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}
