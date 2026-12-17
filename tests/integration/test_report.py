from datetime import UTC, datetime
from pathlib import Path

from demo_rag.backends import Backend
from demo_rag.experiments import ground_truth
from reporting.evidence import collect
from reporting.markdown import render
from reporting.report import Report, build_report
from run_registry import findings as registry
from sqlalchemy import Engine
from stubs import seed_full_run


def _report(engine: Engine, root: Path, run_id: str) -> Report:
    with engine.connect() as conn:
        evidence = collect(conn, root, run_id, ground_truth("case_0007"))
    assert evidence is not None
    return build_report(
        evidence, report_id="rep_test", generated_at=datetime.now(UTC).isoformat(), commit="abc123"
    )


def test_report_hashes_itself_and_detects_an_edit(
    engine: Engine, artifact_root: Path, stub_backend: Backend
) -> None:
    run_id = seed_full_run(engine, artifact_root, stub_backend)
    report = _report(engine, artifact_root, run_id)
    assert report.report_sha256 == report.computed_sha256()
    again = Report.model_validate_json(report.model_dump_json())
    assert again.report_sha256 == again.computed_sha256()
    edited = again.model_copy(update={"code_commit": "someone-else"})
    assert edited.report_sha256 != edited.computed_sha256()


def test_report_carries_pinned_evidence_and_markdown_adds_nothing(
    engine: Engine, artifact_root: Path, stub_backend: Backend
) -> None:
    run_id = seed_full_run(engine, artifact_root, stub_backend)
    with engine.begin() as conn:
        registry.store_finding(
            conn,
            run_id=run_id,
            template="note",
            evidence_class="inferred",
            claim="Looks <b>stale</b> | [link](x)\nsecond line",
            caveats=[],
            evidence=[("run", run_id)],
            author="R. Searcher",
        )
    report = _report(engine, artifact_root, run_id)
    assert report.invocations[0].token_ids is not None  # opted in
    (measurement,) = report.measurements
    assert measurement.verified and measurement.artifact_sha256 and measurement.sae
    (experiment,) = report.experiments
    assert experiment.trial_count == 25 and experiment.manifest_sha256 == experiment.manifest.sha256
    text = render(report)
    assert report.report_sha256 in text and "### Intervened" in text
    assert "R. Searcher" in text and "&lt;b>stale" in text and "\\[link](x) second line" in text


def test_a_run_without_opt_in_yields_hashes_only(engine: Engine, artifact_root: Path) -> None:
    from demo_rag.pipeline import run_case
    from trace_ingest.exporter import make_tracer_provider

    tracer = make_tracer_provider(engine).get_tracer("test")
    run_id = run_case(engine, tracer, artifact_root, "case_0007", "stale_version").run_id
    report = _report(engine, artifact_root, run_id)
    body = report.model_dump_json()
    assert report.run.answer_text is None and report.invocations[0].token_ids is None
    assert "Plan Delta cap is" not in body  # no document or prompt text
    assert any("did not opt in" in item for item in report.missing_data)
