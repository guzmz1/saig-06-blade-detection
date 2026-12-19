import type {
  AlertItem,
  DashboardStats,
  DemoSample,
  DetectionRecord,
  DetectorSettings,
  EvalReport,
  HealthInfo,
  ReviewLog,
} from './types';

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) msg = String(data.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => request<HealthInfo>('/api/health'),
  getStats: () => request<DashboardStats>('/api/stats'),
  getSamples: () => request<{ total: number; samples: DemoSample[] }>('/api/samples'),
  getSettings: () => request<DetectorSettings>('/api/settings'),
  updateSettings: (payload: Partial<DetectorSettings>) =>
    request<DetectorSettings>('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  detectSample: (sampleId: string) =>
    request<DetectionRecord>(`/api/detect/sample/${encodeURIComponent(sampleId)}`, {
      method: 'POST',
    }),
  detectSingle: (file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    return request<DetectionRecord>('/api/detect/single', {
      method: 'POST',
      body: fd,
    });
  },
  detectBatch: (files: File[]) => {
    const fd = new FormData();
    files.forEach((f) => fd.append('files', f));
    return request<{
      processed_count: number;
      error_count: number;
      total_alerts: number;
      total_suppressed: number;
      avg_inference_ms: number;
      results: DetectionRecord[];
      errors: { filename: string; error: string }[];
    }>('/api/detect/batch', {
      method: 'POST',
      body: fd,
    });
  },
  listDetections: (filterMode: 'all' | 'alert' | 'suppressed' | 'pending' = 'all', limit = 40) =>
    request<{ total: number; items: DetectionRecord[] }>(
      `/api/detections?filter_mode=${filterMode}&limit=${limit}`
    ),
  getDetection: (id: number) => request<DetectionRecord>(`/api/detections/${id}`),
  deleteDetection: (id: number) =>
    request<{ deleted: boolean; id: number }>(`/api/detections/${id}`, { method: 'DELETE' }),
  reviewAlert: (
    alertId: number,
    status: 'confirmed' | 'false_positive' | 'handled',
    note: string
  ) =>
    request<AlertItem>(`/api/alerts/${alertId}/review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status, note }),
    }),
  getReviewLogs: (limit = 30) => request<{ items: ReviewLog[] }>(`/api/review-logs?limit=${limit}`),
  getEvalReport: () => request<EvalReport>('/api/eval-report'),
};
