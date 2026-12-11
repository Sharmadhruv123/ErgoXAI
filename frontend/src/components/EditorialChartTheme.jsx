import React from 'react';

export function EditorialTooltip({ active, payload, label, unit = '' }) {
  if (!active || !payload || payload.length === 0) return null;

  return (
    <div
      style={{
        background: '#17171b',
        border: '1px solid rgba(255, 255, 255, 0.24)',
        padding: '10px 12px',
        minWidth: 160,
        boxShadow: '0 10px 26px rgba(0, 0, 0, 0.45)',
      }}
    >
      {label !== undefined && label !== null && (
        <div
          style={{
            fontFamily: "'Barlow Condensed', sans-serif",
            fontSize: '0.82rem',
            letterSpacing: '0.08em',
            textTransform: 'uppercase',
            color: '#f4f4f6',
            borderBottom: '1px solid rgba(255,255,255,0.12)',
            paddingBottom: 5,
            marginBottom: 7,
          }}
        >
          {label}
        </div>
      )}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
        {payload.map((entry, idx) => (
          <div
            key={idx}
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: 14,
              fontSize: '0.76rem',
            }}
          >
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, color: '#c9cad1' }}>
              <span
                style={{
                  width: 8,
                  height: 8,
                  display: 'inline-block',
                  background: entry.color || entry.fill || '#3b82f6',
                }}
              />
              {entry.name}
            </span>
            <strong className="mono" style={{ color: '#ffffff' }}>
              {typeof entry.value === 'number' ? entry.value.toFixed(2).replace(/\.00$/, '') : entry.value}
              {unit}
            </strong>
          </div>
        ))}
      </div>
    </div>
  );
}

export function ChartGradientDefs() {
  return (
    <defs>
      <linearGradient id="gradBlue" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stopColor="#60a5fa" stopOpacity={0.95} />
        <stop offset="100%" stopColor="#2563eb" stopOpacity={0.28} />
      </linearGradient>
      <linearGradient id="gradTerracotta" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stopColor="#f0715d" stopOpacity={0.95} />
        <stop offset="100%" stopColor="#c94a38" stopOpacity={0.25} />
      </linearGradient>
      <linearGradient id="gradEmerald" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stopColor="#34d399" stopOpacity={0.85} />
        <stop offset="100%" stopColor="#059669" stopOpacity={0.12} />
      </linearGradient>
      <linearGradient id="gradAreaBlue" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stopColor="#3b82f6" stopOpacity={0.45} />
        <stop offset="95%" stopColor="#3b82f6" stopOpacity={0.02} />
      </linearGradient>
      <linearGradient id="gradAreaTerracotta" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stopColor="#d95d48" stopOpacity={0.42} />
        <stop offset="95%" stopColor="#d95d48" stopOpacity={0.02} />
      </linearGradient>
      <linearGradient id="gradHorizPos" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0%" stopColor="#2563eb" stopOpacity={0.45} />
        <stop offset="100%" stopColor="#60a5fa" stopOpacity={0.95} />
      </linearGradient>
      <linearGradient id="gradHorizNeg" x1="1" y1="0" x2="0" y2="0">
        <stop offset="0%" stopColor="#c94a38" stopOpacity={0.45} />
        <stop offset="100%" stopColor="#f0715d" stopOpacity={0.95} />
      </linearGradient>
      <linearGradient id="gradHorizGreen" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0%" stopColor="#059669" stopOpacity={0.45} />
        <stop offset="100%" stopColor="#34d399" stopOpacity={0.95} />
      </linearGradient>
    </defs>
  );
}
