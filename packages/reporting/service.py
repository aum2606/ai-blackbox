"""Export a run's report: build, store both files as artifacts, and record the findings."""

import uuid
from datetime import UTC, datetime
from pathlib import Path

from evidence_store.artifacts import put_bytes
from run_registry import findings as finding_registry
from run_registry import reports
from sqlalchemy import Connection

from reporting.evidence import GroundTruth, collect
from reporting.markdown import render
from reporting.report import build_report


def export_report(
    conn: Connection, root: Path, run_id: str, ground_truth: GroundTruth
) -> reports.ReportRecord | None:
    """``None`` if the run does not exist. An exported report is never changed."""
    evidence = collect(conn, root, run_id, ground_truth)
    if evidence is None:
        return None
    report = build_report(
        evidence,
        report_id=f"rep_{uuid.uuid4().hex}",
        generated_at=datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
    )
    json_id = put_bytes(
        conn,
        root,
        report.model_dump_json(indent=2).encode("utf-8"),
        mime_type="application/json",
        category="derived",
    )
    markdown_id = put_bytes(
        conn, root, render(report).encode("utf-8"), mime_type="text/markdown", category="derived"
    )
    record = reports.record_report(
        conn,
        report_id=report.report_id,
        run_id=run_id,
        report_version=report.report_version,
        report_sha256=report.report_sha256,
        json_artifact_id=json_id,
        markdown_artifact_id=markdown_id,
    )
    for finding in report.findings:
        if finding.template == "note":  # already stored when it was written
            continue
        finding_registry.store_finding(
            conn,
            run_id=run_id,
            template=finding.template,
            evidence_class=finding.evidence_class,
            claim=finding.claim,
            caveats=finding.caveats,
            evidence=[(e.type, e.id) for e in finding.evidence] + [("report", report.report_id)],
        )
    return record
