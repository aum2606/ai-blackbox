"""The versioned report: the single source from which the Markdown is rendered (ADR-014).

``report_sha256`` covers every other field, so an edited report is detected. Text and token IDs
appear only when the run opted in to content capture.
"""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from experiment_engine.manifest import Manifest
from feature_analysis.release import SAE_RELEASE, SAE_REVISION
from pydantic import BaseModel, ConfigDict

from reporting.evidence import RunEvidence
from reporting.findings import derive, missing_data, notes
from reporting.model import Finding

REPORT_VERSION = "0.1.0"
# Deterministic CPU values; a reproduction further off than this is a mismatch.
TOLERANCES = {
    "delta_patch": 1e-6,
    "sham_delta_max_abs": 1e-6,
    "random_site": 1e-6,
    "activation_l2_norm": 1e-4,
    "feature_value": 1e-5,
}
LIMITATIONS = (
    "pythia-70m is a very small model; nothing here says how larger models behave.",
    "Activation sizes and feature labels are not explanations of the model's reasoning.",
    "A change under patching applies to this model, case and setup only.",
)
_REPO = Path(__file__).resolve().parents[2]


class _Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TokenIdsEntry(_Entry):
    prompt: list[int]
    output: list[int]


class RunEntry(_Entry):
    run_id: str
    case_id: str
    retrieval_fault: str
    question_variant: int
    trace_id: str | None
    status: str
    error_type: str | None
    capture_content: bool
    answer_text: str | None
    expected_answer: str


class DocumentEntry(_Entry):
    id: str
    doc_key: str
    version: int
    sha256: str
    valid_from: str
    valid_to: str | None
    rank: int
    score: float


class InvocationEntry(_Entry):
    id: str
    span_id: str | None
    model_id: str
    model_revision: str
    tokenizer_revision: str
    prompt_sha256: str
    output_sha256: str | None
    sampling_config: dict[str, Any]
    neural_access: str
    token_ids: TokenIdsEntry | None


class SpanEntry(_Entry):
    span_id: str
    parent_span_id: str | None
    name: str
    status_code: str


class SaeEntry(_Entry):
    release: str
    revision: str
    layer: int
    features: list[tuple[int, float]]
    relative_error: float


class MeasurementEntry(_Entry):
    id: str
    invocation_id: str
    kind: str
    hook_name: str
    layer: int | None
    token_position: int
    final_prompt_token: bool
    artifact_sha256: str
    verified: bool
    purged: bool = False
    summary: dict[str, float]
    sae: SaeEntry | None


class ExperimentEntry(_Entry):
    experiment_id: str
    manifest: Manifest
    manifest_sha256: str
    status: str
    attempt_number: int
    error_type: str | None
    summary: dict[str, Any] | None
    trial_count: int
    result_artifact_sha256: str | None


class Report(_Entry):
    report_version: str
    report_id: str
    generated_at: str
    code_commit: str
    fixture_manifest_sha256: str
    sae_release: str
    sae_revision: str
    run: RunEntry
    documents: list[DocumentEntry]
    invocations: list[InvocationEntry]
    spans: list[SpanEntry]
    measurements: list[MeasurementEntry]
    experiments: list[ExperimentEntry]
    findings: list[Finding]
    missing_data: list[str]
    limitations: list[str]
    tolerances: dict[str, float]
    report_sha256: str = ""

    def computed_sha256(self) -> str:
        body = self.model_dump(mode="json", exclude={"report_sha256"})
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def code_commit() -> str:
    """The commit that produced the report; ``+dirty`` if the tree had uncommitted changes."""

    def git(*args: str) -> str:
        return subprocess.run(  # noqa: S603 - fixed arguments, no user input
            ["git", *args],  # noqa: S607
            cwd=_REPO,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        return f"{commit}+dirty" if git("status", "--porcelain") else commit
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def build_report(
    e: RunEvidence, *, report_id: str, generated_at: str, commit: str | None = None
) -> Report:
    run = e.run
    commit = commit or code_commit()
    findings = derive(e) + notes(e)
    missing = missing_data(e)
    if commit == "unknown":
        missing.append("The code commit is unknown (not a git checkout).")
    caveats = [c for f in findings for c in f.caveats]
    report = Report(
        report_version=REPORT_VERSION,
        report_id=report_id,
        generated_at=generated_at,
        code_commit=commit,
        fixture_manifest_sha256=e.ground_truth.fixture_manifest_sha256,
        sae_release=SAE_RELEASE,
        sae_revision=SAE_REVISION,
        run=RunEntry(
            run_id=run.id,
            case_id=run.dataset_case_id,
            retrieval_fault=run.retrieval_fault,
            question_variant=run.question_variant,
            trace_id=run.trace_id,
            status=run.status,
            error_type=run.error_type,
            capture_content=run.capture_content,
            answer_text=run.answer_text,
            expected_answer=e.ground_truth.expected_answer,
        ),
        documents=[
            DocumentEntry(
                id=r.document.id,
                doc_key=r.document.doc_key,
                version=r.document.version,
                sha256=r.document.sha256,
                valid_from=r.document.valid_from,
                valid_to=r.document.valid_to,
                rank=r.rank,
                score=r.score,
            )
            for r in run.retrievals
        ],
        invocations=[
            InvocationEntry(
                id=i.id,
                span_id=i.span_id,
                model_id=i.model_id,
                model_revision=i.model_revision,
                tokenizer_revision=i.tokenizer_revision,
                prompt_sha256=i.prompt_sha256,
                output_sha256=i.output_sha256,
                sampling_config=i.sampling_config,
                neural_access=i.neural_access,
                token_ids=(
                    TokenIdsEntry(prompt=ids.prompt, output=ids.output)
                    if (ids := e.token_ids.get(i.id))
                    else None
                ),
            )
            for i in run.invocations
        ],
        spans=[
            SpanEntry(
                span_id=s.span_id,
                parent_span_id=s.parent_span_id,
                name=s.name,
                status_code=s.status_code,
            )
            for s in e.spans
        ],
        measurements=[
            MeasurementEntry(
                id=m.measurement.id,
                invocation_id=m.measurement.invocation_id,
                kind=m.measurement.kind,
                hook_name=m.measurement.hook_name,
                layer=m.measurement.layer,
                token_position=m.measurement.token_position,
                final_prompt_token=m.final_prompt_token,
                artifact_sha256=m.artifact_sha256,
                verified=m.verified,
                purged=m.purged,
                summary=m.measurement.summary,
                sae=(
                    SaeEntry(
                        release=m.encoding.sae_release,
                        revision=m.encoding.sae_revision,
                        layer=m.encoding.layer,
                        features=m.encoding.features,
                        relative_error=m.encoding.relative_error,
                    )
                    if m.encoding
                    else None
                ),
            )
            for m in e.measurements
        ],
        experiments=[
            ExperimentEntry(
                experiment_id=x.record.id,
                manifest=x.manifest,
                manifest_sha256=x.record.manifest_sha256,
                status=x.attempt.status,
                attempt_number=x.attempt.attempt_number,
                error_type=x.attempt.error_type,
                summary=x.attempt.summary,
                trial_count=x.trial_count,
                result_artifact_sha256=x.result_artifact_sha256,
            )
            for x in e.experiments
        ],
        findings=findings,
        missing_data=missing,
        limitations=list(dict.fromkeys([*LIMITATIONS, *caveats])),
        tolerances=dict(TOLERANCES),
    )
    return report.model_copy(update={"report_sha256": report.computed_sha256()})
