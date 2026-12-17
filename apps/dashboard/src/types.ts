// Mirrors the /v1 response models (apps/api/blackbox_api/schemas.py). The checked-in OpenAPI
// snapshot (tests/contract/openapi_v1.json) is the contract: update both together.

export interface DocumentOut {
  id: string;
  doc_key: string;
  version: number;
  sha256: string;
  valid_from: string;
  valid_to: string | null; // null marks the current version
  artifact_id: string | null;
}

export interface RetrievalOut {
  rank: number;
  score: number;
  document: DocumentOut;
}

export interface InvocationOut {
  id: string;
  run_id: string;
  trace_id: string | null;
  span_id: string | null;
  model_id: string;
  model_revision: string;
  tokenizer_revision: string;
  prompt_sha256: string;
  output_sha256: string | null;
  sampling_config: Record<string, unknown>;
  neural_access: "available" | "unavailable";
  prompt_artifact_id: string | null; // null unless the run opted in to content capture
  created_at: string;
}

export interface ArtifactOut {
  id: string;
  sha256: string;
  mime_type: string;
  nbytes: number;
  category: string;
  parents: string[];
  verified: boolean; // re-hashed on this request
  integrity_error: string | null;
}

export interface MeasurementOut {
  id: string;
  capture_job_id: string;
  kind: "activation" | "logits";
  hook_name: string;
  layer: number | null;
  token_position: number;
  artifact_id: string; // verify with GET /v1/artifacts/{id}; bytes are not served
  dtype: string;
  shape: number[];
  summary: Record<string, number>;
  evidence_class: "measured";
  final_prompt_token: boolean; // the only position comparable across runs
}

export interface CaptureJobOut {
  id: string;
  invocation_id: string;
  status: "queued" | "running" | "completed" | "failed" | "blocked_resource";
  error_type: string | null;
  plan: { hooks: string[]; positions: number[]; include_logits: boolean; sae: boolean };
  replay: Record<string, unknown> | null;
  created_at: string;
  started_at: string | null;
  ended_at: string | null;
}

export interface AnnotationOut {
  label: string;
  status: "unverified" | "human_reviewed" | "experiment_supported";
  labeling_method: string;
  corpus_sha256: string;
  evidence: Record<string, unknown>[];
  evidence_class: "inferred";
}

export interface FeatureOut {
  feature_id: number;
  value: number;
  annotation: AnnotationOut | null;
}

export interface FeatureSetOut {
  measurement_id: string;
  sae_release: string;
  sae_revision: string;
  layer: number;
  k: number;
  relative_error: number;
  recon_l2_error: number;
  input_l2_norm: number;
  evidence_class: "measured";
  features: FeatureOut[];
}

export interface ComparedSideOut {
  measurement_id: string;
  invocation_id: string;
  run_id: string;
  case_id: string;
  retrieval_fault: string;
  question_variant: number;
  relative_error: number;
}

export interface FeatureComparisonOut {
  layer: number;
  aligned_on: "final_prompt_token";
  evidence_class: "measured";
  a: ComparedSideOut;
  b: ComparedSideOut;
  jaccard: number;
  shared: {
    feature_id: number;
    value_a: number;
    value_b: number;
    annotation: AnnotationOut | null;
  }[];
  only_a: FeatureOut[];
  only_b: FeatureOut[];
}

export interface SummaryOut {
  repeats: number;
  m_clean: number;
  m_corrupt: number;
  delta_patch: number; // primary result: M(patch) - M(corrupt)
  delta_patch_values: number[];
  recovery: number | null;
  recovery_reason: string | null;
  sham_delta_max_abs: number;
  random_site: { mean: number; min: number; max: number; values: number[] };
  controls_passed: boolean;
  control_failures: string[];
}

export interface AttemptOut {
  id: string;
  attempt_number: number;
  status: string;
  error_type: string | null;
  alignment: Record<string, unknown> | null;
  summary: SummaryOut | null;
  result_artifact_id: string | null;
  started_at: string | null;
  ended_at: string | null;
}

export interface ExperimentOut {
  id: string;
  status: string;
  manifest_sha256: string;
  manifest: {
    case_id: string;
    question_variant: number;
    model: { model_id: string; revision: string };
    intervention: { layer: number; site: string };
    metric: { target_token_id: number; alternative_token_id: number };
    repeats: number;
    seed_policy: { base_seed: number };
  };
  created_at: string;
  updated_at: string;
  attempts: AttemptOut[];
}

export interface TrialOut {
  condition: "clean" | "corrupt" | "patch" | "sham" | "random_site";
  repeat: number;
  layer: number | null;
  clean_position: number | null;
  corrupt_position: number | null;
  target_logit: number;
  alternative_logit: number;
  metric: number;
}

export interface ResultsOut {
  experiment_id: string;
  attempt_number: number;
  evidence_class: "intervened";
  claim: string;
  summary: SummaryOut;
  trials: TrialOut[];
  result_artifact_id: string | null;
}

export interface EvidenceLink {
  type: string;
  id: string;
}

export interface Finding {
  template: string;
  evidence_class: "observed" | "measured" | "inferred" | "intervened";
  claim: string;
  caveats: string[];
  evidence: EvidenceLink[];
  author: string | null;
}

export interface FindingsOut {
  findings: Finding[];
  missing_data: string[];
}

export interface ReportOut {
  id: string;
  run_id: string;
  report_version: string;
  report_sha256: string;
  created_at: string;
}

export interface SpanOut {
  span_id: string;
  trace_id: string;
  parent_span_id: string | null;
  name: string;
  openinference_span_kind: string | null;
  status_code: string;
  start_time: string;
  end_time: string;
}

export interface AnswerOut {
  captured: boolean;
  text: string | null;
  sha256: string | null;
}

export interface RunOut {
  run_id: string;
  task_id: string;
  case_id: string;
  retrieval_fault: string;
  question_variant: number;
  trace_id: string | null;
  status: string;
  error_type: string | null;
  started_at: string;
  ended_at: string | null;
  answer: AnswerOut;
  expected_answer: string;
  is_correct: boolean | null;
  invocations: InvocationOut[];
  retrievals: RetrievalOut[];
  spans: SpanOut[];
}

export interface ApiErrorBody {
  error: { code: string; message: string; request_id: string };
}
