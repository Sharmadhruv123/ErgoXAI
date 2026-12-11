import React, { useEffect, useState } from 'react';
import { Database, Info } from 'lucide-react';
import Sidebar from './components/Sidebar';
import { useLiveMonitoring } from './hooks/useLiveMonitoring';
import AlertHistoryPage from './pages/AlertHistoryPage';
import DashboardPage from './pages/DashboardPage';
import DatasetManagementPage from './pages/DatasetManagementPage';
import ExplainableAIPage from './pages/ExplainableAIPage';
import LiveMonitoringPage from './pages/LiveMonitoringPage';
import ModelComparisonPage from './pages/ModelComparisonPage';
import PostureAnalysisPage from './pages/PostureAnalysisPage';
import ReportsPage from './pages/ReportsPage';
import { api } from './services/api';

const PAGE_META = {
  dashboard: { title: 'Executive Overview', subtitle: 'Real-time posture telemetry, readiness, and alert pulse' },
  live: { title: 'Live Webcam Studio', subtitle: '33-point MediaPipe skeleton stream & active classifier' },
  posture: { title: 'Posture & Kinematics', subtitle: '26 scale-normalized geometric & motion measurements' },
  xai: { title: 'Explainable AI Studio', subtitle: 'LIME, SHAP, and Grad-CAM attribution inspector' },
  models: { title: 'Model Benchmarking', subtitle: 'Static vs Temporal experiments with confusion matrices' },
  dataset: { title: 'Dataset Management', subtitle: 'Webcam collection, COCO/NTU adapters & leakage-free splits' },
  alerts: { title: 'Ergonomic Alert Log', subtitle: 'Smoothed sustained-hold posture warnings & thresholds' },
  reports: { title: 'Reports & Export', subtitle: 'CSV, Markdown, and JSON experimental summaries' },
};

export default function App() {
  const [activePage, setActivePage] = useState('dashboard');
  const [theme, setTheme] = useState(() => localStorage.getItem('ergo_theme') || 'dark');
  const [mysqlConnected, setMysqlConnected] = useState(null);
  const { liveState, setLiveState, latestAlert, socketConnected } = useLiveMonitoring();

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('ergo_theme', theme);
  }, [theme]);

  useEffect(() => {
    api
      .getHealth()
      .then((h) => setMysqlConnected(Boolean(h?.mysql?.connected)))
      .catch(() => setMysqlConnected(false));
  }, []);

  const toggleTheme = () => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  const meta = PAGE_META[activePage] || PAGE_META.dashboard;

  const renderPage = () => {
    switch (activePage) {
      case 'dashboard':
        return <DashboardPage liveState={liveState} onNavigate={setActivePage} />;
      case 'live':
        return <LiveMonitoringPage liveState={liveState} setLiveState={setLiveState} />;
      case 'posture':
        return <PostureAnalysisPage liveState={liveState} />;
      case 'xai':
        return <ExplainableAIPage />;
      case 'models':
        return <ModelComparisonPage />;
      case 'dataset':
        return <DatasetManagementPage />;
      case 'alerts':
        return <AlertHistoryPage />;
      case 'reports':
        return <ReportsPage />;
      default:
        return <DashboardPage liveState={liveState} onNavigate={setActivePage} />;
    }
  };

  return (
    <div className="app-shell">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        theme={theme}
        onToggleTheme={toggleTheme}
      />

      <main className="main-content">
        <header className="topbar">
          <div>
            <div className="topbar-title">{meta.title}</div>
            <div className="topbar-subtitle">{meta.subtitle}</div>
          </div>

          <div className="topbar-status">
            <span className={`badge ${mysqlConnected ? 'badge-success' : 'badge-muted'}`}>
              <Database size={12} /> MySQL: {mysqlConnected === null ? '...' : mysqlConnected ? 'Connected' : 'Offline'}
            </span>
            <span className={`badge ${socketConnected ? 'badge-success' : 'badge-muted'}`}>
              <span className="pulse-dot" /> WS: {socketConnected ? 'Live' : 'Offline'}
            </span>
            <span className={`badge ${liveState?.camera_running ? 'badge-blue' : 'badge-muted'} mono`}>
              Cam: {liveState?.camera_running ? `${liveState.fps} FPS` : 'Standby'}
            </span>
            {latestAlert && (
              <span className="badge badge-danger">
                Alert: {latestAlert.display_name} ({latestAlert.duration_seconds}s)
              </span>
            )}
          </div>
        </header>

        <div className="page-container">
          <div className="disclaimer-bar">
            <Info size={14} color="var(--brand-accent)" style={{ flexShrink: 0 }} />
            <span>
              <strong>EDUCATIONAL &amp; ERGONOMIC AWARENESS ONLY:</strong> Computer-vision posture measurements and alerts are heuristic approximations, not medical diagnoses.
            </span>
          </div>
          {renderPage()}
        </div>
      </main>
    </div>
  );
}
