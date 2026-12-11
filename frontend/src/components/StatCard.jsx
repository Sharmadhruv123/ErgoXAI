import React from 'react';

export default function StatCard({
  title,
  value,
  subtitle,
  icon: Icon,
  badgeText,
  badgeTone = 'blue',
  monoValue = false,
}) {
  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
        <span className="stat-label">{title}</span>
        {Icon && (
          <div className="kpi-icon-box">
            <Icon size={18} />
          </div>
        )}
      </div>
      <div className={`stat-value ${monoValue ? 'mono' : ''}`}>{value}</div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginTop: 10 }}>
        <span className="card-subtitle">{subtitle}</span>
        {badgeText && <span className={`badge badge-${badgeTone}`}>{badgeText}</span>}
      </div>
    </div>
  );
}
