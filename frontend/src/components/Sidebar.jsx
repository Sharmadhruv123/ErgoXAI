import React, { useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Brain,
  Camera,
  ChevronLeft,
  ChevronRight,
  Database,
  FileText,
  LayoutDashboard,
  Moon,
  Sun,
} from 'lucide-react';

const NAV_GROUPS = [
  {
    section: 'Real-Time Studio',
    items: [
      { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
      { id: 'live', label: 'Live Monitoring', icon: Camera },
      { id: 'posture', label: 'Posture Analysis', icon: Activity },
    ],
  },
  {
    section: 'AI & Explainability',
    items: [
      { id: 'xai', label: 'Explainable AI', icon: Brain },
      { id: 'models', label: 'Model Comparison', icon: BarChart3 },
    ],
  },
  {
    section: 'Data & Governance',
    items: [
      { id: 'dataset', label: 'Dataset Management', icon: Database },
      { id: 'alerts', label: 'Alert History', icon: AlertTriangle },
      { id: 'reports', label: 'Reports', icon: FileText },
    ],
  },
];

export default function Sidebar({ activePage, onNavigate, theme, onToggleTheme }) {
  const [collapsed, setCollapsed] = useState(false);

  return (
    <aside className={`sidebar ${collapsed ? 'collapsed' : ''}`}>
      <div className="brand-box">
        <div className="brand-left">
          <div className="brand-monogram">E·X</div>
          {!collapsed && (
            <div>
              <div className="brand-title">ErgoXAI</div>
              <div className="brand-sub">Est. 2026 · Lab</div>
            </div>
          )}
        </div>
        <button
          type="button"
          className="collapse-btn"
          onClick={() => setCollapsed((c) => !c)}
          title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {collapsed ? <ChevronRight size={14} /> : <ChevronLeft size={14} />}
        </button>
      </div>

      <nav className="nav-list">
        {NAV_GROUPS.map((grp) => (
          <div key={grp.section} style={{ marginBottom: 4 }}>
            {!collapsed && <div className="nav-section-label">{grp.section}</div>}
            {grp.items.map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.id}
                  type="button"
                  title={item.label}
                  className={`nav-item ${activePage === item.id ? 'active' : ''}`}
                  onClick={() => onNavigate(item.id)}
                >
                  <Icon size={16} />
                  {!collapsed && <span>{item.label}</span>}
                </button>
              );
            })}
          </div>
        ))}
      </nav>

      <div className="sidebar-footer">
        <button type="button" className="theme-toggle" onClick={onToggleTheme} title="Toggle Theme">
          {!collapsed && <span>{theme === 'dark' ? 'Charcoal Dark' : 'Editorial Light'}</span>}
          {theme === 'dark' ? <Moon size={15} /> : <Sun size={15} />}
        </button>
      </div>
    </aside>
  );
}
