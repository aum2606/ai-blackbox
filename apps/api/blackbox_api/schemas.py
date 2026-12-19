"""Versioned /v1 request and response models. The dashboard types mirror these."""

from typing import Annotated, Any, Literal

from experiment_engine.manifest import Manifest
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from reporting.model import Finding


class RunCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    retrieval_fault: Literal["none", "stale_version"] = "none"
    # Off by default: answer and document text are stored only on explicit opt-in (ADR-007).
    capture_content: bool = False
    question_variant: Literal[0, 1, 2] = 0  # 0 is the original wording; 1 and 2 are paraphrases


class RunCreated(BaseModel):
    run_id: str
    trace_id: str
    status: str
    error_type: str | None


class _FromRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class DocumentOut(_FromRecord):
    id: str
    doc_key: str
    version: int
    sha256: str
    valid_from: str
    valid_to: str | None  # null marks the current version
    artifact_id: str | None


class RetrievalOut(_FromRecord):
    rank: int
    score: float
    document: DocumentOut


class InvocationOut(_FromRecord):
    id: str
    run_id: str
    trace_id: str | None
    span_id: str | None
    model_id: str
    model_revision: str
    tokenizer_revision: str
    prompt_sha256: str
    output_sha256: str | None
    sampling_config: dict[str, Any]
    neural_access: Literal["available", "unavailable"]
    prompt_artifact_id: str | None  # null unless the run opted in to content capture
    created_at: str


class ArtifactOut(BaseModel):
    id: str
    sha256: str
    mime_type: str
    nbytes: int
    category: str
    parents: list[str]
    purged: bool  # deleted by the retention rule; the hash and audit row remain
    verified: bool  # true only if the stored bytes were re-hashed on this request and match
    integrity_error: str | None  # error code when verified is false


class SpanOut(_FromRecord):
    span_id: str
    trace_id: str
    parent_span_id: str | None
    name: str
    openinference_span_kind: str | None
    status_code: str
    start_time: str
    end_time: str


class AnswerOut(BaseModel):
    captured: bool  # false: the text was not stored; only its hash is known
    purged: bool  # the text was stored but has since expired
    text: str | None
    sha256: str | None


class RunOut(BaseModel):
    run_id: str
    task_id: str
    case_id: str
    retrieval_fault: str
    question_variant: int
    trace_id: str | None
    status: str
    error_type: str | None
    started_at: str
    ended_at: str | None
    answer: AnswerOut
    expected_answer: str  # fixture ground truth, kept separate from any system output
    is_correct: bool | None  # observed; null until the run completed with an answer
    invocations: list[InvocationOut]
    retrievals: list[RetrievalOut]
    spans: list[SpanOut]


class CaptureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hooks: list[str]
    token_positions: list[int]  # negative values count from the end of prompt + output
    include_logits: bool = False
    sae: bool = False  # also encode activations with the pinned SAE (ADR-012)


class CapturePlanOut(BaseModel):
    hooks: list[str]
    positions: list[int]  # resolved absolute positions
    include_logits: bool
    sae: bool


class CaptureJobOut(BaseModel):
    id: str
    invocation_id: str
    status: Literal["queued", "running", "completed", "failed", "blocked_resource"]
    error_type: str | None
    plan: CapturePlanOut
    replay: dict[str, Any] | None  # how the replay was run and how well it matched; null until done
    created_at: str
    started_at: str | None
    ended_at: str | None


class MeasurementOut(_FromRecord):
    id: str
    capture_job_id: str
    kind: Literal["activation", "logits"]
    hook_name: str
    layer: int | None
    token_position: int
    artifact_id: str  # the tensor itself: GET /v1/artifacts/{id} verifies it, bytes are not served
    dtype: str
    shape: list[int]
    summary: dict[str, Any]
    evidence_class: Literal["measured"] = "measured"  # a number read from the model, not a label
    final_prompt_token: bool = False  # the one position that is comparable across runs


class AnnotationOut(BaseModel):
    label: str
    status: Literal["unverified", "human_reviewed", "experiment_supported"]
    labeling_method: str
    corpus_sha256: str
    evidence: list[dict[str, Any]]  # the fixture contexts the label was derived from
    evidence_class: Literal["inferred"] = "inferred"  # a label is an interpretation


class FeatureOut(BaseModel):
    feature_id: int
    value: float
    annotation: AnnotationOut | None  # null: this feature has no candidate label


class FeatureSetOut(BaseModel):
    measurement_id: str
    sae_release: str
    sae_revision: str
    layer: int
    k: int
    relative_error: float  # ||x - x_hat||^2 / ||x - b_dec||^2; not a dataset FVU
    recon_l2_error: float
    input_l2_norm: float
    evidence_class: Literal["measured"] = "measured"
    features: list[FeatureOut]


class ComparedSideOut(BaseModel):
    measurement_id: str
    invocation_id: str
    run_id: str
    case_id: str
    retrieval_fault: str
    question_variant: int
    relative_error: float


class SharedFeatureOut(BaseModel):
    feature_id: int
    value_a: float
    value_b: float
    annotation: AnnotationOut | None


class FeatureComparisonOut(BaseModel):
    layer: int
    aligned_on: Literal["final_prompt_token"] = "final_prompt_token"
    evidence_class: Literal["measured"] = "measured"  # a difference, never a cause
    a: ComparedSideOut
    b: ComparedSideOut
    jaccard: float
    shared: list[SharedFeatureOut]
    only_a: list[FeatureOut]
    only_b: list[FeatureOut]


class ExperimentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    layer: int
    site: str  # first_divergent | prefix:<i> | suffix:<j> (suffix:1 is the final prompt token)
    question_variant: Literal[0, 1, 2] = 0
    repeats: int = Field(default=5, ge=1, le=20)
    base_seed: int = 42


class RandomSiteOut(BaseModel):
    mean: float
    min: float
    max: float
    values: list[float]


class SummaryOut(BaseModel):
    repeats: int
    m_clean: float
    m_corrupt: float
    delta_patch: float  # primary result: M(patch) - M(corrupt)
    delta_patch_values: list[float]
    recovery: float | None  # null when the clean/corrupt gap is too small to normalise
    recovery_reason: str | None
    sham_delta_max_abs: float
    random_site: RandomSiteOut
    controls_passed: bool
    control_failures: list[str]


class AttemptOut(BaseModel):
    id: str
    attempt_number: int
    status: str
    error_type: str | None
    alignment: dict[str, Any] | None
    summary: SummaryOut | None
    result_artifact_id: str | None
    started_at: str | None
    ended_at: str | None


class ExperimentOut(BaseModel):
    id: str
    status: Literal[
        "queued",
        "running",
        "completed",
        "failed",
        "blocked_resource",
        "cancel_requested",
        "cancelled",
    ]
    manifest_sha256: str
    manifest: Manifest
    created_at: str
    updated_at: str
    attempts: list[AttemptOut]


class TrialOut(BaseModel):
    condition: Literal["clean", "corrupt", "patch", "sham", "random_site"]
    repeat: int
    layer: int | None
    clean_position: int | None
    corrupt_position: int | None
    target_logit: float
    alternative_logit: float
    metric: float


class ResultsOut(BaseModel):
    experiment_id: str
    attempt_number: int
    evidence_class: Literal["intervened"] = "intervened"
    claim: str  # what was observed under this intervention, never a general cause
    summary: SummaryOut
    trials: list[TrialOut]
    result_artifact_id: str | None


class NoteIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    author: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class FindingsOut(BaseModel):
    findings: list[Finding]
    missing_data: list[str]  # what is not available, so absence is not read as a result


class ReportIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str


class ReportOut(BaseModel):
    id: str
    run_id: str
    report_version: str
    report_sha256: str
    created_at: str


class HealthOut(BaseModel):
    status: Literal["ok"]


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorOut(BaseModel):
    error: ErrorBody
