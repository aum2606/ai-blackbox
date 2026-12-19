"""Everything stored about one run, gathered in one place for findings and reports."""

import json
from dataclasses import dataclass
from pathlib import Path

from evidence_store.artifacts import ArtifactError, get_verified
from experiment_engine.manifest import Manifest
from run_registry import captures, features, findings, queries
from run_registry import experiments as experiment_registry
from sqlalchemy import Connection
from trace_ingest.queries import SpanRecord, list_spans


@dataclass(frozen=True)
class GroundTruth:
    expected_answer: str
    stale_answer: str
    fixture_manifest_sha256: str


@dataclass(frozen=True)
class MeasurementEvidence:
    measurement: captures.MeasurementRecord
    final_prompt_token: bool
    artifact_sha256: str
    verified: bool  # the stored bytes were re-hashed while collecting
    purged: bool  # the tensor was deleted by the retention rule
    encoding: features.EncodingRecord | None
    annotations: dict[int, features.AnnotationRecord]


@dataclass(frozen=True)
class ExperimentEvidence:
    record: experiment_registry.ExperimentRecord
    manifest: Manifest
    attempt: experiment_registry.AttemptRecord  # the latest completed one, else the latest
    trial_count: int
    result_artifact_sha256: str | None


@dataclass(frozen=True)
class TokenIds:
    prompt: list[int]
    output: list[int]


@dataclass(frozen=True)
class RunEvidence:
    run: queries.RunRecord
    ground_truth: GroundTruth
    spans: tuple[SpanRecord, ...]
    token_ids: dict[str, TokenIds]  # by invocation; only when the run opted in
    measurements: list[MeasurementEvidence]
    captures: list[captures.JobRecord]
    experiments: list[ExperimentEvidence]
    notes: list[findings.NoteRecord]


def _token_ids(
    conn: Connection, root: Path, sequences: dict[str, captures.TokenSequenceRecord]
) -> TokenIds | None:
    if "prompt" not in sequences or "output" not in sequences:
        return None
    try:
        prompt, output = (
            json.loads(get_verified(conn, root, sequences[role].artifact_id))["token_ids"]
            for role in ("prompt", "output")
        )
    except ArtifactError:
        return None  # reported as missing; the artifact check itself shows the corruption
    return TokenIds(prompt, output)


def collect(
    conn: Connection, root: Path, run_id: str, ground_truth: GroundTruth
) -> RunEvidence | None:
    run = queries.get_run(conn, run_id)
    if run is None:
        return None
    token_ids: dict[str, TokenIds] = {}
    measured: list[MeasurementEvidence] = []
    jobs: list[captures.JobRecord] = []
    for invocation in run.invocations:
        sequences = captures.token_sequences(conn, invocation.id)
        if ids := _token_ids(conn, root, sequences):
            token_ids[invocation.id] = ids
        jobs += captures.jobs_for(conn, invocation.id)
        final = sequences["prompt"].n_tokens - 1 if "prompt" in sequences else None
        for measurement in captures.list_measurements(conn, invocation.id):
            artifact = queries.get_artifact(conn, measurement.artifact_id)
            purged = bool(artifact and artifact.purged)
            try:
                get_verified(conn, root, measurement.artifact_id)
                verified = True
            except ArtifactError:
                verified = False
            encoding = features.get_encoding(conn, measurement.id)
            annotations = (
                features.annotations_for(
                    conn, encoding.sae_release, encoding.layer, [f for f, _ in encoding.features]
                )
                if encoding
                else {}
            )
            measured.append(
                MeasurementEvidence(
                    measurement=measurement,
                    final_prompt_token=measurement.token_position == final,
                    artifact_sha256=artifact.sha256 if artifact else "",
                    verified=verified,
                    purged=purged,
                    encoding=encoding,
                    annotations=annotations,
                )
            )
    experiments = []
    for record in experiment_registry.list_experiments(conn, run.dataset_case_id):
        manifest = Manifest.model_validate_json(record.manifest_json)
        if manifest.question_variant != run.question_variant:
            continue
        attempts = experiment_registry.attempts(conn, record.id)
        done = [a for a in attempts if a.status == "completed"]
        attempt = (done or attempts)[-1]
        artifact = (
            queries.get_artifact(conn, attempt.result_artifact_id)
            if attempt.result_artifact_id
            else None
        )
        experiments.append(
            ExperimentEvidence(
                record=record,
                manifest=manifest,
                attempt=attempt,
                trial_count=len(experiment_registry.trials_for(conn, attempt.id)),
                result_artifact_sha256=artifact.sha256 if artifact else None,
            )
        )
    return RunEvidence(
        run=run,
        ground_truth=ground_truth,
        spans=list_spans(conn, run_id),
        token_ids=token_ids,
        measurements=measured,
        captures=jobs,
        experiments=experiments,
        notes=findings.list_notes(conn, run_id),
    )
