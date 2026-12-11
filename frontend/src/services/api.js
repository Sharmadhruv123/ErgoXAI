const API_BASE = '/api';

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  });

  const contentType = res.headers.get('content-type') || '';
  const data = contentType.includes('application/json') ? await res.json() : await res.text();

  if (!res.ok) {
    const message = (data && data.error) || `Request failed (${res.status})`;
    throw new Error(message);
  }
  return data;
}

export const api = {
  getHealth: () => request('/health'),
  startCamera: (payload = {}) =>
    request('/camera/start', { method: 'POST', body: JSON.stringify(payload) }),
  stopCamera: () => request('/camera/stop', { method: 'POST' }),
  getMonitoringLatest: () => request('/monitoring/latest'),
  switchActiveModel: (model) =>
    request('/monitoring/model', { method: 'POST', body: JSON.stringify({ model }) }),

  getDashboardStats: () => request('/dashboard/stats'),
  getPostureHistory: (limit = 60) => request(`/posture/history?limit=${limit}`),

  explainXAI: (payload = {}) =>
    request('/xai/explain', { method: 'POST', body: JSON.stringify(payload) }),

  getModelComparison: () => request('/models/comparison'),
  trainModels: (experiment = 'all') =>
    request('/models/train', { method: 'POST', body: JSON.stringify({ experiment }) }),

  getDatasetStats: () => request('/dataset/stats'),
  recordDatasetSample: (payload) =>
    request('/dataset/record', { method: 'POST', body: JSON.stringify(payload) }),
  prepareDatasetSplits: (payload = {}) =>
    request('/dataset/prepare', { method: 'POST', body: JSON.stringify(payload) }),

  getAlerts: (limit = 50) => request(`/alerts?limit=${limit}`),
  updateAlertConfig: (payload) =>
    request('/alerts/config', { method: 'PUT', body: JSON.stringify(payload) }),

  getReportSummary: () => request('/reports/summary'),
  streamUrl: `${API_BASE}/camera/stream`,
  datasetExportUrl: `${API_BASE}/dataset/export`,
  reportExportUrl: (fmt = 'csv') => `${API_BASE}/reports/export?format=${fmt}`,
};
