export interface AlertItem {
  id: number;
  detection_id: number;
  item_type: 'alert' | 'suppressed';
  label: string;
  category: string;
  confidence: number;
  yolo_confidence: number;
  clip_blade_score: number;
  clip_confuser_score: number;
  confuser_label: string;
  bbox: [number, number, number, number];
  crop_url: string;
  aspect_ratio: number;
  near_person: boolean;
  reason: string;
  review_status: 'pending' | 'confirmed' | 'false_positive' | 'handled' | 'auto_filtered';
  review_note: string;
  reviewed_at: string | null;
}

export interface ReviewLog {
  id: number;
  alert_id: number;
  detection_id: number;
  action: string;
  prev_status: string;
  new_status: string;
  note: string;
  created_at: string;
  filename?: string;
  label?: string;
  confidence?: number;
}

export interface DetectionRecord {
  id: number;
  filename: string;
  image_url: string;
  annotated_url: string;
  width: number;
  height: number;
  inference_ms: number;
  status: 'alert' | 'suppressed' | 'clear';
  alert_count: number;
  suppressed_count: number;
  max_confidence: number;
  source_type: string;
  created_at: string;
  pending_count?: number;
  alerts?: AlertItem[];
  suppressed?: AlertItem[];
  review_logs?: ReviewLog[];
}

export interface DemoSample {
  id: string;
  title: string;
  group: 'positive' | 'negative_confusers' | 'negative_normal';
  sub_category: string;
  expected_alert: boolean;
  description: string;
  image_url: string;
}

export interface DashboardStats {
  total_scans: number;
  total_alerts: number;
  total_suppressed: number;
  avg_inference_ms: number;
  pending_reviews: number;
  confirmed_reviews: number;
  false_positive_reviews: number;
  handled_reviews: number;
}

export interface DetectorSettings {
  detection_threshold: number;
  clip_margin_threshold: number;
  suppress_confuser_threshold: number;
  enable_geometry_filter: boolean;
  enable_person_context: boolean;
}

export interface HealthInfo {
  status: string;
  offline_mode: boolean;
  face_recognition_enabled: boolean;
  auto_enforcement_enabled: boolean;
  model_loaded: boolean;
  model_load_ms: number;
  models: {
    stage1: string;
    stage2: string;
  };
  device: string;
}

export interface EvalReport {
  available: boolean;
  generated_at?: string;
  dataset_name?: string;
  summary?: {
    total_images: number;
    positive_total: number;
    positive_tp: number;
    positive_fn: number;
    recall_pct: number;
    confuser_total: number;
    confuser_fp: number;
    confuser_tn: number;
    confuser_fpr_pct: number;
    normal_total: number;
    normal_fp: number;
    normal_fpr_pct: number;
    precision_pct: number;
    f1_pct: number;
    avg_inference_ms: number;
    median_inference_ms: number;
    p95_inference_ms: number;
    max_inference_ms: number;
    pass_recall_80: boolean;
    pass_confuser_fpr_5: boolean;
    pass_latency_1000ms: boolean;
  };
  by_sub_category?: Record<
    string,
    { total: number; correct: number; alerted: number; suppressed: number }
  >;
}
