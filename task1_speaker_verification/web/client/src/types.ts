export type Decision = "TARGET" | "NON_TARGET" | "SILENCE";

export interface ModelMeta {
  id: string;
  label: string;
  description: string;
  threshold: number;
  ready: boolean;
  is_default: boolean;
}

export interface HealthStatus {
  status: string;
  storage: string;
  mlService: {
    status: string;
    device?: string;
    cuda_name?: string | null;
    sample_rate?: number;
    models: ModelMeta[];
  };
}

export interface EnrollmentQuality {
  status: "AUDIO_OK" | "TOO_SHORT" | "LOW_SPEECH" | "CLIPPING" | string;
  total_sec: number;
  voiced_sec: number;
  speech_ratio: number;
  rms_db: number;
  snr_proxy_db: number;
  peak_abs: number;
  message: string;
}

export interface SpeakerProfile {
  id: string;
  name: string;
  notes: string;
  modelsAvailable: string[];
  waveformPeaks: number[];
  quality: EnrollmentQuality;
  createdAt: string;
}

export interface DatasetSpeakerOption {
  speaker_id: string;
  label: string;
  clip_count: number;
  sample_clip?: string;
}

export interface VerdictEvent {
  timestamp_sec: number;
  decision: Decision;
  raw_score: number;
  smoothed_score: number;
  threshold: number;
  speech_ratio: number;
  rms_db: number;
  latency_ms: number;
}

export interface VerifyFileResult {
  decision: Decision;
  model_tier: string;
  aggregate_score: number;
  utterance_score: number;
  threshold: number;
  avg_latency_ms: number;
  speech_ratio: number;
  chunks: VerdictEvent[];
  metadata: { duration_sec: number };
}

export interface VerificationSessionRecord {
  id: string;
  speakerId: string;
  speakerName: string;
  modelTier: string;
  mode: "live_mic" | "file_stream" | "single_file";
  finalDecision: Decision;
  avgScore: number;
  maxScore: number;
  threshold: number;
  avgLatencyMs: number;
  chunkCount: number;
  durationSec: number;
  sourceLabel: string;
  createdAt: string;
}

export interface BenchmarkModel {
  id: string;
  label: string;
  description: string;
  threshold: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  eer_percent: number;
  far_percent: number;
  frr_percent: number;
  confusion_matrix: number[][];
  avg_latency_ms_cpu: number | null;
  avg_latency_ms_gpu: number | null;
  rtf_cpu: number;
}

export interface BenchmarksPayload {
  dataset: {
    name: string;
    train_split: string;
    eval_split: string;
    num_test_trials: number;
    positive_trials: number;
    negative_trials: number;
  };
  models: Record<string, BenchmarkModel>;
  figures: string[];
}
