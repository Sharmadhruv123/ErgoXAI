import React, { useEffect, useState } from 'react';
import { BarChart3, Play, RefreshCw } from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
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
import ConfusionMatrix from '../components/ConfusionMatrix';
import { ChartGradientDefs, EditorialTooltip } from '../components/EditorialChartTheme';
import { api } from '../services/api';

const RADAR_COLORS = ['#3b82f6', '#d95d48', '#34d399', '#f59e0b'];

function ExperimentSection({ title, subtitle, models }) {
  const evaluated = models.filter((m) => m.status === 'Evaluated');
  const chartData = evaluated.map((m) => ({
    name: m.display_name,
    accuracy: Number((m.accuracy * 100).toFixed(1)),
    precision: Number((m.precision * 100).toFixed(1)),
    recall: Number((m.recall * 100).toFixed(1)),
    f1: Number((m.f1_score * 100).toFixed(1)),
    latency: Number(m.inference_time_ms || 0),
  }));

  const radarMetrics =
    evaluated.length > 0
      ? ['accuracy', 'precision', 'recall', 'f1'].map((metricKey) => {
          const row = { metric: metricKey.toUpperCase() };
          evaluated.forEach((m) => {
            const raw = metricKey === 'f1' ? m.f1_score : m[metricKey];
            row[m.display_name] = Number((Number(raw || 0) * 100).toFixed(1));
          });
          return row;
        })
      : [];

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <div className="card-title">{title}</div>
          <div className="card-subtitle">{subtitle}</div>
        </div>
        <span className="badge badge-blue mono">
          {evaluated.length}/{models.length} Evaluated
        </span>
      </div>

      <div className="table-wrap" style={{ marginBottom: 18 }}>
        <table className="data-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Input Representation</th>
              <th>Status</th>
              <th>Accuracy</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1-Score</th>
              <th>Latency</th>
              <th>FPS Cap</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.model_key}>
                <td style={{ fontWeight: 700 }}>{m.display_name}</td>
                <td>{m.input_type}</td>
                <td>
                  <span className={`badge ${m.status === 'Evaluated' ? 'badge-success' : 'badge-muted'}`}>
                    {m.status}
                  </span>
                </td>
                <td className="mono">{m.accuracy !== null ? `${(m.accuracy * 100).toFixed(2)}%` : 'Not evaluated'}</td>
                <td className="mono">{m.precision !== null ? m.precision.toFixed(4) : 'Not evaluated'}</td>
                <td className="mono">{m.recall !== null ? m.recall.toFixed(4) : 'Not evaluated'}</td>
                <td className="mono">{m.f1_score !== null ? m.f1_score.toFixed(4) : 'Not evaluated'}</td>
                <td className="mono">{m.inference_time_ms !== null ? `${m.inference_time_ms} ms` : 'Not evaluated'}</td>
                <td className="mono">{m.fps_capacity !== null ? `${m.fps_capacity}` : 'Not evaluated'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {chartData.length > 0 && (
        <div className="grid-3 chart-stage" style={{ marginBottom: 18 }}>
          <div style={{ width: '100%', height: 245 }}>
            <div className="form-label" style={{ marginBottom: 8 }}>Accuracy &amp; F1 Benchmark (%)</div>
            <ResponsiveContainer>
              <BarChart data={chartData}>
                <ChartGradientDefs />
                <CartesianGrid strokeDasharray="2 4" stroke="var(--border-color)" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: 'var(--text-muted)' }} axisLine={false} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 10, fill: 'var(--text-muted)' }} axisLine={false} />
                <Tooltip content={<EditorialTooltip unit="%" />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                <Legend wrapperStyle={{ fontSize: '0.72rem' }} />
                <Bar dataKey="accuracy" name="Accuracy (%)" fill="url(#gradBlue)" animationDuration={850} />
                <Bar dataKey="f1" name="Macro F1 (%)" fill="url(#gradTerracotta)" animationDuration={950} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div style={{ width: '100%', height: 245 }}>
            <div className="form-label" style={{ marginBottom: 8 }}>Multi-Metric Footprint (%)</div>
            <ResponsiveContainer>
              <RadarChart data={radarMetrics}>
                <PolarGrid stroke="var(--border-color)" />
                <PolarAngleAxis dataKey="metric" tick={{ fontSize: 10, fill: 'var(--text-secondary)' }} />
                <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
                <Tooltip content={<EditorialTooltip unit="%" />} />
                <Legend wrapperStyle={{ fontSize: '0.7rem' }} />
                {evaluated.map((m, idx) => (
                  <Radar
                    key={m.model_key}
                    name={m.display_name}
                    dataKey={m.display_name}
                    stroke={RADAR_COLORS[idx % RADAR_COLORS.length]}
                    fill={RADAR_COLORS[idx % RADAR_COLORS.length]}
                    fillOpacity={0.16}
                    animationDuration={900}
                  />
                ))}
              </RadarChart>
            </ResponsiveContainer>
          </div>

          <div style={{ width: '100%', height: 245 }}>
            <div className="form-label" style={{ marginBottom: 8 }}>Per-Sample Latency (ms)</div>
            <ResponsiveContainer>
              <AreaChart data={chartData}>
                <ChartGradientDefs />
                <CartesianGrid strokeDasharray="2 4" stroke="var(--border-color)" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: 'var(--text-muted)' }} axisLine={false} />
                <YAxis tick={{ fontSize: 10, fill: 'var(--text-muted)' }} axisLine={false} />
                <Tooltip content={<EditorialTooltip unit=" ms" />} />
                <Area
                  type="monotone"
                  dataKey="latency"
                  name="Latency"
                  stroke="#d95d48"
                  strokeWidth={2.2}
                  fill="url(#gradAreaTerracotta)"
                  activeDot={{ r: 5, fill: '#ffffff', stroke: '#d95d48', strokeWidth: 2 }}
                  animationDuration={900}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      <div className="grid-2">
        {models.map((m) => (
          <div
            key={m.model_key}
            style={{
              padding: 14,
              border: '1px solid var(--border-color)',
              background: 'var(--bg-surface-alt)',
            }}
          >
            <div className="form-label" style={{ marginBottom: 10, color: 'var(--text-primary)' }}>
              {m.display_name} — Confusion Matrix
            </div>
            <ConfusionMatrix matrix={m.confusion_matrix} labels={m.class_labels || []} />
          </div>
        ))}
      </div>
    </div>
  );
}

export default function ModelComparisonPage() {
  const [models, setModels] = useState({});
  const [trainingExp, setTrainingExp] = useState(null);
  const [error, setError] = useState(null);
  const [tab, setTab] = useState('all');

  const loadComparison = async () => {
    setError(null);
    try {
      const res = await api.getModelComparison();
      setModels(res.models || {});
    } catch (err) {
      setError(err.message);
    }
  };

  useEffect(() => {
    loadComparison();
  }, []);

  const handleTrain = async (experiment) => {
    setTrainingExp(experiment);
    setError(null);
    try {
      const res = await api.trainModels(experiment);
      setModels(res.comparison || {});
    } catch (err) {
      setError(err.message);
    } finally {
      setTrainingExp(null);
    }
  };

  const staticModels = ['ann', 'knn', 'cnn'].map((k) => models[k]).filter(Boolean);
  const temporalModels = ['rnn', 'lstm', 'gru', 'bilstm'].map((k) => models[k]).filter(Boolean);

  return (
    <>
      <div className="card">
        <div className="card-header" style={{ flexWrap: 'wrap' }}>
          <div>
            <div className="card-title">
              <BarChart3 size={18} color="var(--brand-accent)" />
              Model Benchmarking &amp; Training Lab
            </div>
            <div className="card-subtitle">
              Consistent splits per experiment: Static (ANN vs KNN vs CNN) &amp; Temporal (RNN vs LSTM vs GRU vs Bi-LSTM)
            </div>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
            <div className="tab-strip">
              {[
                { id: 'all', label: 'All (7)' },
                { id: 'static', label: 'Static (3)' },
                { id: 'temporal', label: 'Temporal (4)' },
              ].map((t) => (
                <button
                  key={t.id}
                  type="button"
                  className={`tab-btn ${tab === t.id ? 'active' : ''}`}
                  onClick={() => setTab(t.id)}
                >
                  {t.label}
                </button>
              ))}
            </div>
            <button type="button" className="btn btn-outline" onClick={loadComparison}>
              <RefreshCw size={13} /> Refresh
            </button>
            <button
              type="button"
              className="btn btn-outline"
              disabled={Boolean(trainingExp)}
              onClick={() => handleTrain('static')}
            >
              <Play size={13} /> {trainingExp === 'static' ? 'Training Static...' : 'Train Static'}
            </button>
            <button
              type="button"
              className="btn btn-outline"
              disabled={Boolean(trainingExp)}
              onClick={() => handleTrain('temporal')}
            >
              <Play size={13} /> {trainingExp === 'temporal' ? 'Training Temporal...' : 'Train Temporal'}
            </button>
            <button
              type="button"
              className="btn btn-primary"
              disabled={Boolean(trainingExp)}
              onClick={() => handleTrain('all')}
            >
              <Play size={13} /> {trainingExp === 'all' ? 'Training All 7...' : 'Train All 7'}
            </button>
          </div>
        </div>
        {error && <div className="error-banner">{error}</div>}
      </div>

      {(tab === 'all' || tab === 'static') && (
        <ExperimentSection
          title="Experiment 1: Static Posture Classification (ANN vs KNN vs CNN)"
          subtitle="Evaluated on consistent recording-isolated static_test.csv"
          models={staticModels}
        />
      )}

      {(tab === 'all' || tab === 'temporal') && (
        <ExperimentSection
          title="Experiment 2: Temporal Activity Classification (RNN vs LSTM vs GRU vs Bi-LSTM)"
          subtitle="Evaluated on consistent 30-frame sequence windows in temporal_splits.npz"
          models={temporalModels}
        />
      )}
    </>
  );
}
