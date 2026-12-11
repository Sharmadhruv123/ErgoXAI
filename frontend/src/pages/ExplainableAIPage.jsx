import React, { useState } from 'react';
import { Brain, Eye, Layers, Sparkles } from 'lucide-react';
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

export default function ExplainableAIPage() {
  const [xaiData, setXaiData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState('all');

  const runExplanation = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.explainXAI({ methods: ['lime', 'shap', 'gradcam'] });
      setXaiData(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const lime = xaiData?.lime;
  const shap = xaiData?.shap;
  const gradcam = xaiData?.gradcam;

  return (
    <>
      <div className="card">
        <div className="card-header" style={{ flexWrap: 'wrap' }}>
          <div>
            <div className="card-title">
              <Brain size={18} color="var(--brand-accent)" />
              Explainable AI Attribution Studio
            </div>
            <div className="card-subtitle">
              Real-time model-grounded explanations: LIME &amp; SHAP for tabular ANN; Grad-CAM for spatial CNN
            </div>
          </div>
          <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
            <div className="tab-strip">
              {[
                { id: 'all', label: 'All Methods' },
                { id: 'lime', label: 'LIME' },
                { id: 'shap', label: 'SHAP' },
                { id: 'gradcam', label: 'Grad-CAM' },
              ].map((t) => (
                <button
                  key={t.id}
                  type="button"
                  className={`tab-btn ${activeTab === t.id ? 'active' : ''}`}
                  onClick={() => setActiveTab(t.id)}
                >
                  {t.label}
                </button>
              ))}
            </div>
            <button type="button" className="btn btn-primary" onClick={runExplanation} disabled={loading}>
              <Sparkles size={14} /> {loading ? 'Computing Attributions...' : 'Explain Latest Live Frame'}
            </button>
          </div>
        </div>

        {error && <div className="error-banner">{error}</div>}
        {!xaiData && !loading && (
          <div className="empty-state">
            Start Live Monitoring (with trained ANN and CNN models) and click <strong>Explain Latest Live Frame</strong> to inspect real LIME weights, SHAP Shapley values, and Grad-CAM attention heatmaps.
          </div>
        )}
      </div>

      {xaiData && (
        <div className="grid-2">
          {(activeTab === 'all' || activeTab === 'lime') && (
            <div className="card" style={activeTab === 'lime' ? { gridColumn: '1 / -1' } : undefined}>
              <div className="card-header">
                <div>
                  <div className="card-title">
                    <Layers size={15} color="var(--brand-primary)" /> LIME Local Rule Attribution (ANN)
                  </div>
                  <div className="card-subtitle">Blue supports predicted posture; terracotta opposes it</div>
                </div>
                {lime?.available && <span className="badge badge-blue">{lime.predicted_class}</span>}
              </div>
              {!lime?.available ? (
                <div className="empty-state">{lime?.reason || 'LIME unavailable'}</div>
              ) : (
                <>
                  <div
                    style={{
                      padding: 12,
                      border: '1px solid var(--border-color)',
                      background: 'var(--bg-surface-alt)',
                      fontSize: '0.82rem',
                      marginBottom: 14,
                    }}
                  >
                    {lime.summary}
                  </div>
                  <div className="chart-stage" style={{ width: '100%', height: 290 }}>
                    <ResponsiveContainer>
                      <BarChart layout="vertical" data={lime.contributions} margin={{ left: 10, right: 16 }}>
                        <ChartGradientDefs />
                        <CartesianGrid strokeDasharray="2 4" stroke="var(--border-color)" horizontal={false} />
                        <XAxis type="number" tick={{ fontSize: 10, fill: 'var(--text-muted)' }} axisLine={false} />
                        <YAxis dataKey="feature" type="category" width={145} tick={{ fontSize: 10, fill: 'var(--text-secondary)' }} axisLine={false} />
                        <Tooltip content={<EditorialTooltip />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                        <ReferenceLine x={0} stroke="var(--border-strong)" />
                        <Bar
                          dataKey="weight"
                          name="LIME Weight"
                          background={{ fill: 'rgba(255,255,255,0.03)' }}
                          animationDuration={900}
                        >
                          {lime.contributions.map((entry, idx) => (
                            <Cell
                              key={idx}
                              fill={entry.weight >= 0 ? 'url(#gradHorizPos)' : 'url(#gradHorizNeg)'}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </>
              )}
            </div>
          )}

          {(activeTab === 'all' || activeTab === 'shap') && (
            <div className="card" style={activeTab === 'shap' ? { gridColumn: '1 / -1' } : undefined}>
              <div className="card-header">
                <div>
                  <div className="card-title">
                    <Brain size={15} color="var(--brand-accent)" /> SHAP Feature Contributions (ANN)
                  </div>
                  <div className="card-subtitle">Positive vs negative KernelExplainer Shapley shifts</div>
                </div>
                {shap?.available && (
                  <span className="badge badge-blue mono">Base: {shap.base_value}</span>
                )}
              </div>
              {!shap?.available ? (
                <div className="empty-state">{shap?.reason || 'SHAP unavailable'}</div>
              ) : (
                <>
                  <div
                    style={{
                      padding: 12,
                      border: '1px solid var(--border-color)',
                      background: 'var(--bg-surface-alt)',
                      fontSize: '0.82rem',
                      marginBottom: 14,
                    }}
                  >
                    {shap.summary}
                  </div>
                  <div className="chart-stage" style={{ width: '100%', height: 290 }}>
                    <ResponsiveContainer>
                      <BarChart layout="vertical" data={shap.features} margin={{ left: 10, right: 16 }}>
                        <ChartGradientDefs />
                        <CartesianGrid strokeDasharray="2 4" stroke="var(--border-color)" horizontal={false} />
                        <XAxis type="number" tick={{ fontSize: 10, fill: 'var(--text-muted)' }} axisLine={false} />
                        <YAxis dataKey="feature" type="category" width={145} tick={{ fontSize: 10, fill: 'var(--text-secondary)' }} axisLine={false} />
                        <Tooltip content={<EditorialTooltip />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                        <ReferenceLine x={0} stroke="var(--border-strong)" />
                        <Bar
                          dataKey="shap_value"
                          name="SHAP Value"
                          background={{ fill: 'rgba(255,255,255,0.03)' }}
                          animationDuration={950}
                        >
                          {shap.features.map((entry, idx) => (
                            <Cell
                              key={idx}
                              fill={entry.shap_value >= 0 ? 'url(#gradHorizGreen)' : 'url(#gradHorizNeg)'}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </>
              )}
            </div>
          )}

          {(activeTab === 'all' || activeTab === 'gradcam') && (
            <div className="card" style={{ gridColumn: '1 / -1' }}>
              <div className="card-header">
                <div>
                  <div className="card-title">
                    <Eye size={15} color="var(--brand-accent)" /> Grad-CAM Spatial Attention Heatmap (CNN)
                  </div>
                  <div className="card-subtitle">
                    Visualizes convolutional activations (`gradcam_target_conv`) over the live frame
                  </div>
                </div>
                {gradcam?.available && (
                  <span className="badge badge-blue mono">
                    {gradcam.predicted_class} ({(gradcam.confidence * 100).toFixed(1)}%)
                  </span>
                )}
              </div>
              {!gradcam?.available ? (
                <div className="empty-state">{gradcam?.reason || 'Grad-CAM unavailable'}</div>
              ) : (
                <div className="grid-asymmetric" style={{ alignItems: 'center' }}>
                  <div className="grid-2">
                    <div>
                      <div className="form-label" style={{ marginBottom: 6 }}>Webcam + Grad-CAM Overlay</div>
                      <img
                        src={gradcam.overlay_image}
                        alt="Grad-CAM Overlay"
                        style={{ width: '100%', border: '1px solid var(--border-color)' }}
                      />
                    </div>
                    <div>
                      <div className="form-label" style={{ marginBottom: 6 }}>Raw Activation Map</div>
                      <img
                        src={gradcam.heatmap_image}
                        alt="Grad-CAM Heatmap"
                        style={{ width: '100%', border: '1px solid var(--border-color)' }}
                      />
                    </div>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                    <div
                      style={{
                        padding: 12,
                        border: '1px solid var(--border-color)',
                        background: 'var(--bg-surface-alt)',
                        fontSize: '0.84rem',
                      }}
                    >
                      {gradcam.summary}
                    </div>
                    {Object.entries(gradcam.region_attention || {}).map(([region, score]) => {
                      const pct = Math.max(0, Math.min(100, score * 100));
                      return (
                        <div key={region}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: 4 }}>
                            <span style={{ textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                              {region.replaceAll('_', ' ')}
                            </span>
                            <strong className="mono">{pct.toFixed(1)}%</strong>
                          </div>
                          <div className="progress-track">
                            <div className="progress-fill" style={{ width: `${pct}%`, background: '#d95d48' }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </>
  );
}
