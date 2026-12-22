export interface ModelMeta {
  id: string;
  label: string;
  description: string;
  available: boolean;
  detector_backend: string;
  ocr_backend: string;
}

export interface HealthData {
  status: string;
  storage: string;
  mlService: {
    status: string;
    device?: string;
    cuda_name?: string | null;
    models: ModelMeta[];
  };
}

export interface SampleItem {
  name: string;
  kind: "image" | "video";
  url: string;
}

export interface PlateDetection {
  bbox: number[];
  det_confidence: number;
  ocr_confidence: number;
  combined_confidence: number;
  raw_text: string;
  final_text: string;
  display_text: string;
  format_type: "INDIAN_HSRP" | "INDIAN_BH" | "GENERIC";
  is_valid: boolean;
  state_code: string | null;
  state_name: string | null;
  corrected: boolean;
  skew_angle_deg: number;
  mean_luma: number;
  lighting_action: string;
  is_two_line: boolean;
  raw_crop_b64: string;
  rectified_crop_b64: string;
  enhanced_crop_b64: string;
}

export interface DetectImageResponse {
  tier: string;
  image_width: number;
  image_height: number;
  annotated_image_b64: string;
  timings_ms: {
    detect_ms: number;
    rectify_ms: number;
    ocr_ms: number;
    total_ms: number;
  };
  plates: PlateDetection[];
}

export interface SightingRecord {
  track_id: number;
  first_seen_sec: number;
  last_seen_sec: number;
  frame_count: number;
  consensus_plate: string;
  display_plate: string;
  raw_text: string;
  format_type: "INDIAN_HSRP" | "INDIAN_BH" | "GENERIC";
  state_code: string | null;
  state_name: string | null;
  avg_confidence: number;
  lighting_action: string;
  skew_angle_deg: number;
  is_two_line: boolean;
  best_crop_b64: string | null;
}

export interface ProcessVideoResponse {
  tier: string;
  frames_processed: number;
  fps: number;
  duration_sec: number;
  avg_frame_ms: number;
  annotated_video_url: string | null;
  sightings: SightingRecord[];
}

export interface AuditSighting {
  _id: string;
  plateText: string;
  displayText: string;
  rawText: string;
  formatType: "INDIAN_HSRP" | "INDIAN_BH" | "GENERIC";
  stateCode: string | null;
  stateName: string | null;
  confidence: number;
  tier: string;
  sourceType: "image" | "video" | "webcam";
  sourceName: string;
  lightingAction: string;
  skewAngleDeg: number;
  isTwoLine: boolean;
  latencyMs: number;
  cropPreviewB64: string;
  createdAt: string;
}

export interface MetricsPayload {
  generated_at: string;
  detection: Record<string, {
    map50: number;
    map50_95: number;
    precision: number;
    recall: number;
    f1: number;
    mean_iou: number;
    latency_ms: number;
    n_images: number;
    n_gt_boxes: number;
  }>;
  ocr: Record<string, {
    n_samples: number;
    exact_match: number;
    exact_match_ci95: number[];
    cer: number;
    char_accuracy: number;
    cer_ci95: number[];
    indian_valid_rate: number;
    rectify_ms: number;
    ocr_ms: number;
  }>;
  ablation: Record<string, Record<string, {
    exact_match: number;
    cer: number;
    char_accuracy: number;
    indian_valid_rate: number;
  }>>;
  unseen_indian_e2e: Record<string, {
    n_images: number;
    n_gt_plates: number;
    det_recall_50: number;
    e2e_exact_match: number;
    e2e_cer: number;
    avg_total_ms: number;
  }>;
  stress_suite: Record<string, {
    raw_exact_match: number;
    raw_cer: number;
    enhanced_exact_match: number;
    enhanced_cer: number;
  }>;
  stress_tier: string;
  latency: Record<string, {
    detect_ms: number;
    rectify_ms: number;
    ocr_ms: number;
    total_ms: number;
    fps: number;
  }>;
  models: ModelMeta[];
}
