"""/v1 findings, researcher notes and report export."""

from pathlib import Path
from typing import Any

from demo_rag.experiments import ground_truth
from evidence_store.artifacts import ArtifactError, get_verified
from fastapi import APIRouter
from fastapi.responses import PlainTextResponse
from reporting.evidence import RunEvidence, collect
from reporting.findings import derive, missing_data, notes
from reporting.model import Finding
from reporting.report import Report
from reporting.service import export_report
from run_registry import findings as finding_registry
from run_registry import queries, reports
from sqlalchemy import Connection, Engine

from blackbox_api.errors import ApiError
from blackbox_api.schemas import ErrorOut, FindingsOut, NoteIn, ReportIn, ReportOut

_ERRORS: dict[int | str, dict[str, Any]] = {404: {"model": ErrorOut}}


def _run(conn: Connection, run_id: str) -> queries.RunRecord:
    run = queries.get_run(conn, run_id)
    if run is None:
        raise ApiError(404, "RUN_NOT_FOUND", f"unknown run {run_id!r}")
    return run


def report_router(engine: Engine, store_root: Path) -> APIRouter:
    router = APIRouter(prefix="/v1")

    def _evidence(conn: Connection, run_id: str) -> RunEvidence:
        run = _run(conn, run_id)
        truth = ground_truth(run.dataset_case_id, run.question_variant)
        evidence = collect(conn, store_root, run_id, truth)
        if evidence is None:  # the run was just read in this connection
            raise ApiError(404, "RUN_NOT_FOUND", f"unknown run {run_id!r}")
        return evidence

    def _content(conn: Connection, artifact_id: str) -> bytes:
        try:
            return get_verified(conn, store_root, artifact_id)
        except ArtifactError as err:  # a damaged report is never served as if it were fine
            raise ApiError(500, err.code, "the stored report failed verification") from err

    @router.get("/runs/{run_id}/findings", response_model=FindingsOut, responses=_ERRORS)
    def get_findings(run_id: str) -> FindingsOut:
        with engine.connect() as conn:
            evidence = _evidence(conn, run_id)
        return FindingsOut(
            findings=derive(evidence) + notes(evidence), missing_data=missing_data(evidence)
        )

    @router.post("/runs/{run_id}/notes", status_code=201, response_model=Finding, responses=_ERRORS)
    def add_note(run_id: str, body: NoteIn) -> Finding:
        """A researcher's interpretation: always ``inferred``, attributed, never edited."""
        with engine.begin() as conn:
            _run(conn, run_id)
            finding_registry.store_finding(
                conn,
                run_id=run_id,
                template="note",
                evidence_class="inferred",
                claim=body.text,
                caveats=[],
                evidence=[("run", run_id)],
                author=body.author,
            )
            evidence = _evidence(conn, run_id)
        return notes(evidence)[-1]

    @router.post("/reports", status_code=201, response_model=ReportOut, responses=_ERRORS)
    def create_report(body: ReportIn) -> ReportOut:
        with engine.begin() as conn:
            run = _run(conn, body.run_id)
            truth = ground_truth(run.dataset_case_id, run.question_variant)
            record = export_report(conn, store_root, body.run_id, truth)
        if record is None:
            raise ApiError(404, "RUN_NOT_FOUND", f"unknown run {body.run_id!r}")
        return ReportOut.model_validate(vars(record))

    @router.get("/reports", response_model=list[ReportOut])
    def list_reports(run_id: str | None = None) -> list[ReportOut]:
        with engine.connect() as conn:
            return [ReportOut.model_validate(vars(r)) for r in reports.list_reports(conn, run_id)]

    def _record(conn: Connection, report_id: str) -> reports.ReportRecord:
        record = reports.get_report(conn, report_id)
        if record is None:
            raise ApiError(404, "REPORT_NOT_FOUND", f"unknown report {report_id!r}")
        return record

    @router.get("/reports/{report_id}", response_model=Report, responses=_ERRORS)
    def get_report(report_id: str) -> Report:
        with engine.connect() as conn:
            data = _content(conn, _record(conn, report_id).json_artifact_id)
        return Report.model_validate_json(data)

    @router.get(
        "/reports/{report_id}/markdown", response_class=PlainTextResponse, responses=_ERRORS
    )
    def get_report_markdown(report_id: str) -> PlainTextResponse:
        with engine.connect() as conn:
            data = _content(conn, _record(conn, report_id).markdown_artifact_id)
        return PlainTextResponse(data.decode("utf-8"), media_type="text/markdown; charset=utf-8")

    return router
