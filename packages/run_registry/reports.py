"""Exported report records. The content itself lives in the artifact store and is never edited."""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Connection, text


@dataclass(frozen=True)
class ReportRecord:
    id: str
    run_id: str
    report_version: str
    report_sha256: str
    json_artifact_id: str
    markdown_artifact_id: str
    created_at: str


def record_report(
    conn: Connection,
    *,
    report_id: str,
    run_id: str,
    report_version: str,
    report_sha256: str,
    json_artifact_id: str,
    markdown_artifact_id: str,
) -> ReportRecord:
    record = ReportRecord(
        report_id,
        run_id,
        report_version,
        report_sha256,
        json_artifact_id,
        markdown_artifact_id,
        datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
    )
    conn.execute(
        text(
            "INSERT INTO reports (id, run_id, report_version, report_sha256, json_artifact_id,"
            " markdown_artifact_id, created_at) VALUES (:id, :run_id, :report_version,"
            " :report_sha256, :json_artifact_id, :markdown_artifact_id, :created_at)"
        ),
        vars(record),
    )
    return record


def _record(row: Any) -> ReportRecord:
    return ReportRecord(**row._mapping)


def get_report(conn: Connection, report_id: str) -> ReportRecord | None:
    row = conn.execute(text("SELECT * FROM reports WHERE id = :id"), {"id": report_id}).first()
    return None if row is None else _record(row)


def list_reports(conn: Connection, run_id: str | None = None) -> list[ReportRecord]:
    rows = conn.execute(
        text("SELECT * FROM reports WHERE :run IS NULL OR run_id = :run ORDER BY created_at, id"),
        {"run": run_id},
    )
    return [_record(r) for r in rows]
