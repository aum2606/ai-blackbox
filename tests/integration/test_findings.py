"""Findings are templated from stored evidence; nothing is claimed without a link."""

from pathlib import Path
from typing import Any

import pytest
from demo_rag.backends import FIXTURE_BACKEND, Backend
from demo_rag.experiments import ground_truth, submit_experiment
from demo_rag.pipeline import run_case
from experiment_worker.experiments import run_experiment_once
from experiment_worker.worker import run_once
from feature_analysis.release import SAE_RELEASE, SAE_REVISION
from instrumentation.plan import build_plan
from reporting.evidence import RunEvidence, collect
from reporting.findings import derive, missing_data, notes
from run_registry import captures, features
from run_registry import findings as registry
from sqlalchemy import Engine, text
from stubs import StubCaptureAdapter, StubModel, StubSAE
from trace_ingest.exporter import make_tracer_provider

HOOK = "blocks.3.hook_resid_post"


def _run(engine: Engine, root: Path, capture: bool, backend: Backend | None = None) -> str:
    tracer = make_tracer_provider(engine).get_tracer("test")
    return run_case(
        engine,
        tracer,
        root,
        "case_0007",
        "stale_version",
        capture_content=capture,
        backend=backend or FIXTURE_BACKEND,
    ).run_id


def _collect(engine: Engine, root: Path, run_id: str) -> RunEvidence:
    with engine.connect() as conn:
        evidence = collect(conn, root, run_id, ground_truth("case_0007"))
    assert evidence is not None
    return evidence


def full_evidence(engine: Engine, root: Path, backend: Backend) -> str:
    """A run with capture, SAE features, a label and one completed experiment."""
    run_id = _run(engine, root, True, backend)
    plan = build_plan([HOOK], [2], include_logits=False, n_tokens=5, sae=True)
    with engine.begin() as conn:
        invocation = conn.execute(
            text("SELECT id FROM model_invocations WHERE run_id = :r"), {"r": run_id}
        ).scalar_one()
        captures.create_job(
            conn, invocation_id=invocation, plan_json=plan.canonical_json(), plan_sha256=plan.sha256
        )
        features.upsert_annotation(
            conn,
            sae_release=SAE_RELEASE,
            sae_revision=SAE_REVISION,
            layer=3,
            feature_id=7,
            label='tokens: " cap" x5',
            labeling_method="fixture_max_activation_v1",
            evidence=[{"case_id": "case_0007"}],
            corpus_sha256="c" * 64,
        )
    run_once(engine, root, StubCaptureAdapter, sae_factory=StubSAE)
    submit_experiment(
        engine, StubModel().tokenize, case_id="case_0007", layer=3, site="first_divergent"
    )
    run_experiment_once(engine, root, StubModel)
    return run_id


def test_fixture_run_states_what_was_seen_and_what_is_missing(
    engine: Engine, artifact_root: Path
) -> None:
    evidence = _collect(engine, artifact_root, _run(engine, artifact_root, False))
    claims = {f.template: f.claim for f in derive(evidence)}
    assert claims["retrieval.version"] == (
        "Retrieval returned plan_delta version 1, superseded on 2026-09-01."
    )
    assert "matches the superseded value '500 units'" in claims["answer.correctness"]
    assert set(claims) == {"retrieval.version", "answer.correctness"}
    missing = " ".join(missing_data(evidence))
    assert "did not opt in" in missing and "No neural access" in missing
    assert "No experiments for case_0007" in missing


def test_every_template_links_to_rows_that_exist(
    engine: Engine, artifact_root: Path, stub_backend: Backend
) -> None:
    evidence = _collect(engine, artifact_root, full_evidence(engine, artifact_root, stub_backend))
    found = derive(evidence)
    by_template = {f.template: f for f in found}
    assert {
        "retrieval.version",
        "answer.correctness",
        "capture.activation",
        "features.top",
        "features.label",
        "experiment.effect",
    } <= set(by_template)
    classes = {t: f.evidence_class for t, f in by_template.items()}
    assert classes["capture.activation"] == "measured"
    assert classes["features.label"] == "inferred"
    assert classes["experiment.effect"] == "intervened"
    assert "checksum verified" in by_template["capture.activation"].claim
    assert "controls passed" in by_template["experiment.effect"].claim
    assert by_template["experiment.effect"].caveats
    assert missing_data(evidence) == []
    with engine.begin() as conn:  # storing checks that every link resolves
        for finding in found:
            registry.store_finding(
                conn,
                run_id=evidence.run.id,
                template=finding.template,
                evidence_class=finding.evidence_class,
                claim=finding.claim,
                caveats=finding.caveats,
                evidence=[(link.type, link.id) for link in finding.evidence],
            )


def test_a_tampered_tensor_and_a_failed_sham_are_stated(
    engine: Engine, artifact_root: Path, stub_backend: Backend
) -> None:
    run_id = full_evidence(engine, artifact_root, stub_backend)
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE experiment_attempts SET summary_json = json_set(summary_json,"
                " '$.controls_passed', json('false'), '$.sham_delta_max_abs', 0.5)"
            )
        )
    for path in artifact_root.rglob("*"):
        if path.is_file() and path.read_bytes() == b"tensor-2":
            path.write_bytes(b"changed")
    claims = {f.template: f.claim for f in derive(_collect(engine, artifact_root, run_id))}
    assert "checksum FAILED" in claims["capture.activation"]
    assert "not reportable" in claims["experiment.control_failed"]
    assert "experiment.effect" not in claims


def test_findings_need_existing_evidence_and_notes_are_attributed(
    engine: Engine, artifact_root: Path
) -> None:
    run_id = _run(engine, artifact_root, False)
    common: dict[str, Any] = {
        "run_id": run_id,
        "template": "note",
        "evidence_class": "inferred",
        "claim": "The retriever is stale.",
        "caveats": [],
        "author": "A. Researcher",
    }
    with engine.begin() as conn:
        with pytest.raises(registry.EvidenceError):
            registry.store_finding(conn, evidence=[("run", "run_missing")], **common)
        with pytest.raises(registry.EvidenceError):
            registry.store_finding(conn, evidence=[], **common)
        registry.store_finding(conn, evidence=[("run", run_id)], **common)
    (note,) = notes(_collect(engine, artifact_root, run_id))
    assert (note.evidence_class, note.author) == ("inferred", "A. Researcher")
