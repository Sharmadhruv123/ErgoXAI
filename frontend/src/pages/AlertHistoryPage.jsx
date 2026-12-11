import React, { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, Save, Sliders } from 'lucide-react';
import StatCard from '../components/StatCard';
import { api } from '../services/api';

export default function AlertHistoryPage() {
  const [alerts, setAlerts] = useState([]);
  const [source, setSource] = useState('session');
  const [sustained, setSustained] = useState(5.0);
  const [cooldown, setCooldown] = useState(15.0);
  const [confThresh, setConfThresh] = useState(0.65);
  const [statusMsg, setStatusMsg] = useState(null);

  const loadAlerts = async () => {
    try {
      const res = await api.getAlerts(100);
      setAlerts(res.alerts || []);
      setSource(res.source || 'session');
      if (res.config) {
        setSustained(res.config.sustained_seconds);
        setCooldown(res.config.cooldown_seconds);
        setConfThresh(res.config.confidence_threshold);
      }
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadAlerts();
  }, []);

  const handleSaveConfig = async (e) => {
    e.preventDefault();
    setStatusMsg(null);
    const res = await api.updateAlertConfig({
      sustained_seconds: Number(sustained),
      cooldown_seconds: Number(cooldown),
      confidence_threshold: Number(confThresh),
    });
    setSustained(res.config.sustained_seconds);
    setCooldown(res.config.cooldown_seconds);
    setConfThresh(res.config.confidence_threshold);
    setStatusMsg('Alert thresholds saved.');
  };

  const highCount = alerts.filter((a) => a.severity === 'high').length;
  const medCount = alerts.filter((a) => a.severity !== 'high').length;

  return (
    <>
      <div className="grid-3">
        <StatCard
          title="Total Recorded Alerts"
          value={alerts.length}
          subtitle={`Backing store: ${source}`}
          icon={AlertTriangle}
          monoValue
        />
        <StatCard
          title="High Severity Holds"
          value={highCount}
          subtitle="Sustained >= 2x threshold"
          badgeTone={highCount > 0 ? 'danger' : 'success'}
          badgeText={highCount > 0 ? 'Review' : 'Clear'}
          monoValue
        />
        <StatCard
          title="Medium Severity Holds"
          value={medCount}
          subtitle={`Threshold: ${sustained}s`}
          badgeTone={medCount > 0 ? 'warning' : 'success'}
          badgeText={medCount > 0 ? 'Noted' : 'Clear'}
          monoValue
        />
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              <Sliders size={18} color="var(--brand-primary)" />
              Sustained Risky Posture Engine Settings
            </div>
            <div className="card-subtitle">
              Majority smoothing prevents single-frame noise; cooldown prevents per-frame alert spam
            </div>
          </div>
          <span className="badge badge-blue">Store: {source}</span>
        </div>

        <form onSubmit={handleSaveConfig} className="grid-4" style={{ alignItems: 'end' }}>
          <div className="form-group">
            <label className="form-label">Sustained Duration (seconds)</label>
            <input
              type="number"
              step="0.5"
              min="1"
              className="form-control mono"
              value={sustained}
              onChange={(e) => setSustained(e.target.value)}
            />
          </div>
          <div className="form-group">
            <label className="form-label">Cooldown Between Alerts (s)</label>
            <input
              type="number"
              step="1"
              min="2"
              className="form-control mono"
              value={cooldown}
              onChange={(e) => setCooldown(e.target.value)}
            />
          </div>
          <div className="form-group">
            <label className="form-label">Min Confidence Threshold</label>
            <input
              type="number"
              step="0.05"
              min="0.1"
              max="0.99"
              className="form-control mono"
              value={confThresh}
              onChange={(e) => setConfThresh(e.target.value)}
            />
          </div>
          <button type="submit" className="btn btn-primary">
            <Save size={15} /> Save Thresholds
          </button>
        </form>
        {statusMsg && (
          <div className="badge badge-success" style={{ marginTop: 12, padding: '7px 12px' }}>
            <CheckCircle2 size={14} /> {statusMsg}
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">Alert History Log</div>
        </div>
        {alerts.length === 0 ? (
          <div className="empty-state">No ergonomic posture warnings have been recorded yet.</div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Date &amp; Time</th>
                  <th>Detected Posture</th>
                  <th>Duration</th>
                  <th>Severity</th>
                  <th>Model</th>
                  <th>Message</th>
                </tr>
              </thead>
              <tbody>
                {alerts.map((a, idx) => (
                  <tr key={a.id || idx}>
                    <td className="mono">{new Date(a.timestamp).toLocaleString()}</td>
                    <td style={{ fontWeight: 700 }}>{a.display_name || a.posture_label}</td>
                    <td className="mono">{Number(a.duration_seconds).toFixed(1)}s</td>
                    <td>
                      <span className={`badge ${a.severity === 'high' ? 'badge-danger' : 'badge-warning'}`}>
                        {a.severity}
                      </span>
                    </td>
                    <td className="mono">{(a.model_used || 'N/A').toUpperCase()}</td>
                    <td>{a.message}</td>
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
