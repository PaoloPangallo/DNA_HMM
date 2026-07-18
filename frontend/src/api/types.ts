export type Split = "train" | "validation" | "test";

export interface SegmentMetadata {
  id: string;
  chrom: string;
  start: number;
  end: number;
  split: Split;
  length: number;
  gc_fraction: number;
}

export interface SegmentSummary extends SegmentMetadata {
  sequence_preview: string;
}

export interface SegmentDetail extends SegmentMetadata {
  sequence: string;
}

export type ProbabilityPair = [number, number];
export type EmissionRow = [number, number, number, number];

export interface HMMParameters {
  pi: ProbabilityPair;
  transition: [ProbabilityPair, ProbabilityPair];
  emission: [EmissionRow, EmissionRow];
}

export interface TrainRequest {
  segment_ids?: string[];
  max_iterations?: number;
  tolerance?: number;
  restarts?: number;
  seed?: number;
}

export interface TrainingRunSummary {
  run: number;
  final_log_likelihood: number;
  converged: boolean;
  iterations: number;
}

export interface TrainTaskResponse {
  task_id: string;
}

export interface TrainProgress {
  restart: number;
  total_restarts: number;
  iteration: number;
  total_iterations: number;
}

export interface TrainStatusResponse {
  status: "pending" | "running" | "completed" | "error";
  progress: TrainProgress | null;
  result?: TrainResponse;
  error?: string;
}

export interface TrainResponse {
  initial_parameters: HMMParameters;
  parameters: HMMParameters;
  history: number[];
  runs: TrainingRunSummary[];
  converged: boolean;
  iterations: number;
  gc_rich_state: 0 | 1;
  warnings: string[];
}

export interface AnalyzeRequest {
  segment_id: string;
  parameters: HMMParameters;
}

export interface IntervalResponse {
  start: number;
  end: number;
}

export interface MetricsResponse {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface AnalyzeResponse {
  sequence: string;
  log_likelihood: number;
  mean_log_likelihood: number;
  posterior_gc_rich: number[];
  viterbi_path: number[];
  viterbi_log_probability: number;
  viterbi_intervals: IntervalResponse[];
  reference_intervals: IntervalResponse[];
  metrics: MetricsResponse | null;
  gc_rich_state: 0 | 1;
}
