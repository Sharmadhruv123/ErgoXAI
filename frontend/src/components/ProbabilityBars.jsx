import React from 'react';

const CLASS_ORDER = [
  'correct_sitting',
  'slouching',
  'forward_leaning',
  'neck_bending',
  'standing',
  'arm_movement',
];

const RISKY = new Set(['slouching', 'forward_leaning', 'neck_bending']);

export default function ProbabilityBars({ probabilities, predictedClass, predictionAvailable }) {
  if (!predictionAvailable || !probabilities || Object.keys(probabilities).length === 0) {
    return (
      <div className="empty-state">
        Class probability bars appear once a trained model is active during Live Monitoring.
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      {CLASS_ORDER.map((cls) => {
        const prob = Number(probabilities[cls] ?? 0);
        const pct = Math.max(0, Math.min(100, prob * 100));
        const isTop = cls === predictedClass;
        const barColor = RISKY.has(cls) ? (isTop ? '#ef4444' : '#f59e0b') : '#2563eb';
        return (
          <div key={cls}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: 4 }}>
              <span style={{ fontWeight: isTop ? 700 : 500 }}>
                {cls.replaceAll('_', ' ')}
              </span>
              <span className="mono" style={{ fontWeight: isTop ? 700 : 500 }}>
                {pct.toFixed(1)}%
              </span>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{
                  width: `${pct}%`,
                  background: barColor,
                }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
