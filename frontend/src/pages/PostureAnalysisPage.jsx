import React, { useEffect, useState } from 'react';
import { Activity, RefreshCw } from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ChartGradientDefs, EditorialTooltip } from '../components/EditorialChartTheme';
import SkeletonPlotCanvas from '../components/SkeletonPlotCanvas';
import { api } from '../services/api';

const FEATURE_GROUPS = [
  {
    title: 'Head & Neck Kinematics',
    keys: [
      'neck_inclination_deg',
      'neck_lateral_tilt_deg',
      'head_x_offset_norm',
      'head_y_offset_norm',
      'head_z_forward_norm',
      'head_to_shoulder_v_dist',
      'head_to_shoulder_h_dist',
    ],
  },
  {
    title: 'Shoulders & Upper Limbs',
    keys: [
      'shoulder_alignment_diff',
      'shoulder_roll_deg',
      'left_shoulder_angle_deg',
      'right_shoulder_angle_deg',
      'left_elbow_angle_deg',
      'right_elbow_angle_deg',
      'shoulder_width_norm',
    ],
  },
  {
    title: 'Torso, Hips & Symmetry',
    keys: [
      'torso_inclination_deg',
      'torso_forward_lean_z',
      'hip_alignment_diff',
      'hip_roll_deg',
      'body_symmetry_score',
      'torso_height_norm',
      'hip_knee_vertical_ratio',
    ],
  },
  {
    title: 'Temporal Velocity & Stability',
    keys: [
      'wrist_velocity',
      'upper_body_velocity',
      'neck_inclination_delta',
      'torso_inclination_delta',
      'posture_variability_std',
    ],
  },
];

export default function PostureAnalysisPage({ liveState }) {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);

  const loadHistory = async () => {
    setLoading(true);
    try {
      const res = await api.getPostureHistory(50);
      const reversed = [...(res.items || [])].reverse().map((item, idx) => ({
        idx: `#${idx + 1}`,
        neck: Number(Number(item.neck_inclination_deg || 0).toFixed(1)),
        torso: Number(Number(item.torso_inclination_deg || 0).toFixed(1)),
        symmetry: Number((Number(item.body_symmetry_score || 0) * 100).toFixed(1)),
      }));
      setHistory(reversed);
    } catch {
      // Ignore transient errors
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadHistory();
  }, []);

  const m = liveState?.measurements;
  const liveRadarData = m
    ? [
        { axis: 'Neck Angle', value: Math.min(100, (m.neck_inclination_deg / 45) * 100) },
        { axis: 'Torso Angle', value: Math.min(100, (m.torso_inclination_deg / 45) * 100) },
        { axis: 'Shoulder Tilt', value: Math.min(100, Math.abs(m.shoulder_roll_deg) * 3) },
        { axis: 'Symmetry', value: Math.min(100, m.body_symmetry_score * 100) },
        { axis: 'Arm Motion', value: Math.min(100, m.wrist_velocity * 12) },
      ]
    : [];

  const riskIndicators = m
    ? [
        {
          label: 'Neck Inclination',
          value: `${m.neck_inclination_deg.toFixed(1)}°`,
          elevated: m.neck_inclination_deg > 22,
          note: 'Forward/lateral deviation of ear-to-shoulder axis',
        },
        {
          label: 'Torso Inclination',
          value: `${m.torso_inclination_deg.toFixed(1)}°`,
          elevated: m.torso_inclination_deg > 18,
          note: 'Deviation of hip-to-shoulder axis from upright',
        },
        {
          label: 'Shoulder Imbalance',
          value: m.shoulder_alignment_diff.toFixed(3),
          elevated: m.shoulder_alignment_diff > 0.12,
          note: 'Normalized vertical offset between shoulders',
        },
        {
          label: 'Body Symmetry Index',
          value: `${(m.body_symmetry_score * 100).toFixed(1)}%`,
          elevated: m.body_symmetry_score < 0.78,
          note: 'Bilateral upper-body balance score',
        },
      ]
    : [];

  return (
    <>
      <div className="grid-asymmetric">
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">
                <Activity size={17} color="var(--brand-accent)" />
                Kinematic Telemetry Stream
              </div>
              <div className="card-subtitle">
                Neck (°), Torso (°), and Symmetry (%) with ergonomic threshold guides
              </div>
            </div>
            <button type="button" className="btn btn-outline" onClick={loadHistory} disabled={loading}>
              <RefreshCw size={13} /> Refresh
            </button>
          </div>
          {history.length === 0 ? (
            <div className="empty-state">No posture history logged yet. Start Live Monitoring to record telemetry.</div>
          ) : (
            <div className="chart-stage" style={{ width: '100%', height: 300 }}>
              <ResponsiveContainer>
                <AreaChart data={history} margin={{ top: 10, right: 12, left: -10, bottom: 0 }}>
                  <ChartGradientDefs />
                  <CartesianGrid strokeDasharray="2 4" stroke="var(--border-color)" vertical={false} />
                  <XAxis dataKey="idx" tick={{ fontSize: 10, fill: 'var(--text-muted)' }} axisLine={false} />
                  <YAxis tick={{ fontSize: 11, fill: 'var(--text-muted)' }} axisLine={false} />
                  <Tooltip content={<EditorialTooltip />} />
                  <Legend wrapperStyle={{ fontSize: '0.74rem' }} />
                  <ReferenceLine
                    y={22}
                    stroke="#d95d48"
                    strokeDasharray="4 4"
                    label={{ value: 'NECK 22°', fill: '#d95d48', fontSize: 10, position: 'insideTopRight' }}
                  />
                  <Area
                    type="monotone"
                    dataKey="neck"
                    name="Neck (°)"
                    stroke="#3b82f6"
                    strokeWidth={2.2}
                    fill="url(#gradAreaBlue)"
                    activeDot={{ r: 5, fill: '#ffffff', stroke: '#3b82f6', strokeWidth: 2 }}
                    animationDuration={950}
                  />
                  <Area
                    type="monotone"
                    dataKey="torso"
                    name="Torso (°)"
                    stroke="#d95d48"
                    strokeWidth={2.2}
                    fill="url(#gradAreaTerracotta)"
                    activeDot={{ r: 5, fill: '#ffffff', stroke: '#d95d48', strokeWidth: 2 }}
                    animationDuration={1050}
                  />
                  <Area
                    type="monotone"
                    dataKey="symmetry"
                    name="Symmetry (%)"
                    stroke="#34d399"
                    strokeWidth={1.8}
                    fill="url(#gradEmerald)"
                    fillOpacity={0.2}
                    animationDuration={1150}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <SkeletonPlotCanvas
            landmarks={liveState?.landmarks}
            poseDetected={liveState?.pose_detected}
            measurements={m}
          />
          <div className="card">
            <div className="card-header" style={{ marginBottom: 10 }}>
              <div className="card-title">Live Kinematic Radar</div>
              <span className={`badge ${m ? 'badge-blue' : 'badge-muted'}`}>
                {m ? 'Live' : 'Standby'}
              </span>
            </div>
            {!m ? (
              <div className="empty-state">Radar profile activates while Live Monitoring detects a pose.</div>
            ) : (
              <div className="chart-stage" style={{ width: '100%', height: 220 }}>
                <ResponsiveContainer>
                  <RadarChart data={liveRadarData}>
                    <PolarGrid stroke="var(--border-color)" />
                    <PolarAngleAxis dataKey="axis" tick={{ fontSize: 10, fill: 'var(--text-secondary)' }} />
                    <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
                    <Tooltip content={<EditorialTooltip unit="%" />} />
                    <Radar
                      name="Intensity"
                      dataKey="value"
                      stroke="#3b82f6"
                      strokeWidth={2}
                      fill="#3b82f6"
                      fillOpacity={0.28}
                      animationDuration={650}
                    />
                  </RadarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        </div>
      </div>

      {m && (
        <div className="grid-4">
          {riskIndicators.map((ri) => (
            <div className="card" key={ri.label}>
              <span className="stat-label">{ri.label}</span>
              <div className="stat-value mono">{ri.value}</div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 10, gap: 8 }}>
                <span className="card-subtitle">{ri.note}</span>
                <span className={`badge ${ri.elevated ? 'badge-warning' : 'badge-success'}`}>
                  {ri.elevated ? 'Elevated' : 'Nominal'}
                </span>
              </div>
            </div>
          ))}
        </div>
      )}

      <div className="grid-2">
        {FEATURE_GROUPS.map((grp) => (
          <div className="card" key={grp.title}>
            <div className="card-header" style={{ marginBottom: 10 }}>
              <div className="card-title">{grp.title}</div>
              <span className="badge badge-blue mono">{grp.keys.length} metrics</span>
            </div>
            {!m ? (
              <div className="empty-state">Waiting for active pose detection.</div>
            ) : (
              grp.keys.map((k) => (
                <div className="metric-row" key={k}>
                  <span>{k.replaceAll('_', ' ')}</span>
                  <strong className="mono">
                    {typeof m[k] === 'number' ? m[k].toFixed(3) : '—'}
                  </strong>
                </div>
              ))
            )}
          </div>
        ))}
      </div>
    </>
  );
}
