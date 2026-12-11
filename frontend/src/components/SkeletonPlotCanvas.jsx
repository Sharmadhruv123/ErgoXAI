import React from 'react';

const CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 7],
  [0, 4], [4, 5], [5, 6], [6, 8],
  [9, 10],
  [11, 12], [11, 23], [12, 24], [23, 24],
  [11, 13], [13, 15], [15, 17], [15, 19], [15, 21],
  [12, 14], [14, 16], [16, 18], [16, 20], [16, 22],
  [23, 25], [25, 27], [27, 29], [27, 31],
  [24, 26], [26, 28], [28, 30], [28, 32],
];

export default function SkeletonPlotCanvas({ landmarks, poseDetected, measurements }) {
  const width = 320;
  const height = 260;

  const hasPoints = poseDetected && Array.isArray(landmarks) && landmarks.length === 33;

  return (
    <div
      style={{
        background: 'var(--bg-surface)',
        border: '1px solid var(--border-color)',
        padding: 14,
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
        <span className="form-label">33-Point Kinematic Wireframe</span>
        <span className={`badge ${hasPoints ? 'badge-success' : 'badge-muted'}`}>
          {hasPoints ? '33 / 33 Active' : 'Standby'}
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{
          width: '100%',
          height: 220,
          background: '#17171a',
          border: '1px solid var(--border-color)',
          display: 'block',
        }}
      >
        {[65, 130, 195].map((y) => (
          <line key={`hy-${y}`} x1={0} y1={y} x2={width} y2={y} stroke="rgba(255,255,255,0.08)" strokeDasharray="3 3" />
        ))}
        {[80, 160, 240].map((x) => (
          <line key={`vx-${x}`} x1={x} y1={0} x2={x} y2={height} stroke="rgba(255,255,255,0.08)" strokeDasharray="3 3" />
        ))}

        {hasPoints ? (
          <>
            {CONNECTIONS.map(([a, b], idx) => {
              const p1 = landmarks[a];
              const p2 = landmarks[b];
              if (!p1 || !p2 || p1.visibility < 0.3 || p2.visibility < 0.3) return null;
              return (
                <line
                  key={idx}
                  x1={p1.x * width}
                  y1={p1.y * height}
                  x2={p2.x * width}
                  y2={p2.y * height}
                  stroke="#e4e4e7"
                  strokeWidth={2}
                />
              );
            })}
            {landmarks.map((lm) => {
              if (lm.visibility < 0.3) return null;
              const isCore = [0, 11, 12, 15, 16, 23, 24].includes(lm.index);
              return (
                <g key={lm.index}>
                  {isCore && (
                    <circle
                      className="skeleton-joint-pulse"
                      cx={lm.x * width}
                      cy={lm.y * height}
                      r={7}
                      fill="none"
                      stroke="#d95d48"
                      strokeWidth={1}
                    />
                  )}
                  <circle
                    cx={lm.x * width}
                    cy={lm.y * height}
                    r={isCore ? 3.8 : 2.4}
                    fill={isCore ? '#d95d48' : '#3b82f6'}
                    stroke="#ffffff"
                    strokeWidth={1.1}
                  />
                </g>
              );
            })}
          </>
        ) : (
          <text
            x={width / 2}
            y={height / 2}
            textAnchor="middle"
            fill="#8c8d96"
            fontSize="11"
            fontFamily="Inter, sans-serif"
          >
            START CAMERA TO STREAM 33-POINT LANDMARKS
          </text>
        )}
      </svg>

      {measurements && (
        <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 10, fontSize: '0.76rem' }}>
          <span>
            NECK: <strong className="mono">{measurements.neck_inclination_deg.toFixed(1)}°</strong>
          </span>
          <span>
            TORSO: <strong className="mono">{measurements.torso_inclination_deg.toFixed(1)}°</strong>
          </span>
          <span>
            SYMMETRY: <strong className="mono">{(measurements.body_symmetry_score * 100).toFixed(0)}%</strong>
          </span>
        </div>
      )}
    </div>
  );
}
