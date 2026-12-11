import React, { useEffect, useState } from 'react';
import { Download, FileCode, FileSpreadsheet, FileText, RefreshCw } from 'lucide-react';
import { api } from '../services/api';

export default function ReportsPage() {
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);

  const loadReport = async () => {
    setError(null);
    try {
      const data = await api.getReportSummary();
      setReport(data);
    } catch (err) {
      setError(err.message);
    }
  };

  useEffect(() => {
    loadReport();
  }, []);

  return (
    <>
      <div className="card">
        <div className="card-header" style={{ flexWrap: 'wrap' }}>
          <div>
            <div className="card-title">
              <FileText size={18} color="var(--brand-primary)" />
              Performance &amp; Ergonomic Risk Reports
            </div>
            <div className="card-subtitle">
              Download verified model benchmarks, dataset statistics, and sustained posture alert logs
            </div>
          </div>
          <button type="button" className="btn btn-outline" onClick={loadReport}>
            <RefreshCw size={14} /> Refresh Preview
          </button>
        </div>

        <div className="grid-3">
          <a className="card" href={api.reportExportUrl('csv')} download style={{ textDecoration: 'none', color: 'inherit' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <div className="kpi-icon-box"><FileSpreadsheet size={18} /></div>
              <div>
                <div style={{ fontWeight: 700 }}>Export CSV Matrix</div>
                <div className="card-subtitle">Excel-ready model benchmark metrics</div>
              </div>
            </div>
          </a>
          <a className="card" href={api.reportExportUrl('markdown')} download style={{ textDecoration: 'none', color: 'inherit' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <div className="kpi-icon-box"><FileText size={18} /></div>
              <div>
                <div style={{ fontWeight: 700 }}>Export Markdown</div>
                <div className="card-subtitle">Formatted MCA documentation tables</div>
              </div>
            </div>
          </a>
          <a className="card" href={api.reportExportUrl('json')} download style={{ textDecoration: 'none', color: 'inherit' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <div className="kpi-icon-box"><FileCode size={18} /></div>
              <div>
                <div style={{ fontWeight: 700 }}>Export Full JSON</div>
                <div className="card-subtitle">Complete session, dataset &amp; confusion matrices</div>
              </div>
            </div>
          </a>
        </div>

        {error && <div className="error-banner" style={{ marginTop: 14 }}>{error}</div>}
      </div>

      {report && (
        <div className="grid-2">
          <div className="card">
            <div className="card-title" style={{ marginBottom: 12 }}>Session &amp; Evaluation Summary</div>
            <div className="metric-row">
              <span>Generated At</span>
              <strong className="mono">{new Date(report.generated_at).toLocaleString()}</strong>
            </div>
            <div className="metric-row">
              <span>Total Session Detections</span>
              <strong className="mono">{report.session_summary.total_detections}</strong>
            </div>
            <div className="metric-row">
              <span>Active Model</span>
              <strong className="mono">{String(report.session_summary.active_model).toUpperCase()}</strong>
            </div>
            <div className="metric-row">
              <span>Total Recorded Alerts</span>
              <strong className="mono">{report.session_summary.total_alerts}</strong>
            </div>
          </div>

          <div className="card">
            <div className="card-title" style={{ marginBottom: 12 }}>Dataset Readiness Snapshot</div>
            <div className="metric-row">
              <span>Dataset Ready</span>
              <strong>{report.dataset_summary.ready ? 'Yes' : 'No'}</strong>
            </div>
            <div className="metric-row">
              <span>Total Labeled Frames</span>
              <strong className="mono">{report.dataset_summary.total_frames}</strong>
            </div>
            <div className="metric-row">
              <span>Total Recordings</span>
              <strong className="mono">{report.dataset_summary.total_recordings}</strong>
            </div>
            <div className="metric-row">
              <span>Splits Prepared</span>
              <strong>{report.dataset_summary.splits_available ? 'Yes' : 'No'}</strong>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
