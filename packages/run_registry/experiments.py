"""Experiment and attempt lifecycle (ADD §6.4).

A manifest is stored once per hash and never edited. A retry is a new attempt on the same
experiment; a finished attempt is never changed. Statuses: queued, running, completed, failed,
blocked_resource, cancel_requested, cancelled.
"""

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from experiment_engine.summary import Trial
from sqlalchemy import Connection, text

RETRYABLE = ("failed", "blocked_resource", "cancelled")


class NotCancellableError(Exception):
    pass


@dataclass(frozen=True)
class ExperimentRecord:
    id: str
    manifest_json: str
    manifest_sha256: str
    status: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class AttemptRecord:
    id: str
    experiment_id: str
    attempt_number: int
    status: str
    error_type: str | None
    alignment: dict[str, Any] | None
    summary: dict[str, Any] | None
    result_artifact_id: str | None
    started_at: str | None
    ended_at: str | None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _experiment(row: Any) -> ExperimentRecord:
    return ExperimentRecord(
        row.id, row.manifest_json, row.manifest_sha256, row.status, row.created_at, row.updated_at
    )


def _attempt(row: Any) -> AttemptRecord:
    return AttemptRecord(
        id=row.id,
        experiment_id=row.experiment_id,
        attempt_number=row.attempt_number,
        status=row.status,
        error_type=row.error_type,
        alignment=None if row.alignment_json is None else json.loads(row.alignment_json),
        summary=None if row.summary_json is None else json.loads(row.summary_json),
        result_artifact_id=row.result_artifact_id,
        started_at=row.started_at,
        ended_at=row.ended_at,
    )


def get(conn: Connection, experiment_id: str) -> ExperimentRecord | None:
    row = conn.execute(
        text("SELECT * FROM experiments WHERE id = :id"), {"id": experiment_id}
    ).first()
    return None if row is None else _experiment(row)


def list_experiments(conn: Connection, case_id: str | None = None) -> list[ExperimentRecord]:
    rows = conn.execute(
        text(
            "SELECT * FROM experiments WHERE :case IS NULL"
            " OR json_extract(manifest_json, '$.case_id') = :case ORDER BY created_at, id"
        ),
        {"case": case_id},
    )
    return [_experiment(r) for r in rows]


def attempts(conn: Connection, experiment_id: str) -> list[AttemptRecord]:
    rows = conn.execute(
        text("SELECT * FROM experiment_attempts WHERE experiment_id = :id ORDER BY attempt_number"),
        {"id": experiment_id},
    )
    return [_attempt(r) for r in rows]


def _new_attempt(conn: Connection, experiment_id: str, number: int) -> None:
    conn.execute(
        text(
            "INSERT INTO experiment_attempts (id, experiment_id, attempt_number, status)"
            " VALUES (:id, :experiment, :number, 'queued')"
        ),
        {"id": f"att_{uuid.uuid4().hex}", "experiment": experiment_id, "number": number},
    )


def _set_status(conn: Connection, experiment_id: str, status: str) -> None:
    conn.execute(
        text("UPDATE experiments SET status = :status, updated_at = :now WHERE id = :id"),
        {"status": status, "now": _now(), "id": experiment_id},
    )


def submit(
    conn: Connection, *, manifest_json: str, manifest_sha256: str, protocol_version: str
) -> tuple[ExperimentRecord, bool]:
    """Queue a manifest. The same hash returns the same experiment; a failed one is retried."""
    row = conn.execute(
        text("SELECT * FROM experiments WHERE manifest_sha256 = :sha"), {"sha": manifest_sha256}
    ).first()
    if row is None:
        experiment_id = f"exp_{uuid.uuid4().hex}"
        now = _now()
        conn.execute(
            text(
                "INSERT INTO experiments (id, manifest_json, manifest_sha256, protocol_version,"
                " status, created_at, updated_at) VALUES (:id, :manifest, :sha, :version,"
                " 'queued', :now, :now)"
            ),
            {
                "id": experiment_id,
                "manifest": manifest_json,
                "sha": manifest_sha256,
                "version": protocol_version,
                "now": now,
            },
        )
        _new_attempt(conn, experiment_id, 1)
        created = True
    else:
        experiment_id = row.id
        created = row.status in RETRYABLE
        if created:
            _new_attempt(conn, experiment_id, len(attempts(conn, experiment_id)) + 1)
            _set_status(conn, experiment_id, "queued")
    record = get(conn, experiment_id)
    assert record is not None  # noqa: S101 - just written or read in this transaction
    return record, created


def claim_next(conn: Connection) -> tuple[ExperimentRecord, AttemptRecord] | None:
    row = conn.execute(
        text("SELECT id FROM experiments WHERE status = 'queued' ORDER BY updated_at, id LIMIT 1")
    ).first()
    if row is None:
        return None
    claimed = conn.execute(
        text(
            "UPDATE experiments SET status = 'running', updated_at = :now"
            " WHERE id = :id AND status = 'queued'"
        ),
        {"now": _now(), "id": row.id},
    ).rowcount
    if claimed != 1:
        return None
    attempt = attempts(conn, row.id)[-1]
    conn.execute(
        text("UPDATE experiment_attempts SET status = 'running', started_at = :now WHERE id = :id"),
        {"now": _now(), "id": attempt.id},
    )
    record = get(conn, row.id)
    assert record is not None  # noqa: S101 - just claimed
    return record, attempts(conn, row.id)[-1]


def cancel_requested(conn: Connection, experiment_id: str) -> bool:
    record = get(conn, experiment_id)
    return record is not None and record.status == "cancel_requested"


def request_cancel(conn: Connection, experiment_id: str) -> None:
    """A queued experiment stops at once; a running one stops between trials."""
    record = get(conn, experiment_id)
    if record is None or record.status not in ("queued", "running", "cancel_requested"):
        raise NotCancellableError
    if record.status == "queued":
        latest = attempts(conn, experiment_id)[-1]
        finish(conn, experiment_id, latest.id, "cancelled", error_type="CANCELLED")
    else:
        _set_status(conn, experiment_id, "cancel_requested")


def finish(
    conn: Connection,
    experiment_id: str,
    attempt_id: str,
    status: str,
    *,
    error_type: str | None = None,
    alignment: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
    result_artifact_id: str | None = None,
    trials: list[Trial] | None = None,
) -> None:
    """Close an attempt and its experiment; trials are written in the same transaction."""
    changed = conn.execute(
        text(
            "UPDATE experiment_attempts SET status = :status, error_type = :error,"
            " alignment_json = :alignment, summary_json = :summary, result_artifact_id = :artifact,"
            " ended_at = :now WHERE id = :id AND status IN ('queued','running')"
        ),
        {
            "status": status,
            "error": error_type,
            "alignment": None if alignment is None else json.dumps(alignment, sort_keys=True),
            "summary": None if summary is None else json.dumps(summary, sort_keys=True),
            "artifact": result_artifact_id,
            "now": _now(),
            "id": attempt_id,
        },
    ).rowcount
    if changed != 1:
        raise RuntimeError(f"attempt {attempt_id} is not active")
    for trial in trials or []:
        conn.execute(
            text(
                "INSERT INTO experiment_trials (id, attempt_id, condition, repeat, layer,"
                " clean_position, corrupt_position, target_logit, alternative_logit, metric)"
                " VALUES (:id, :attempt, :condition, :repeat, :layer, :clean, :corrupt, :target,"
                " :alternative, :metric)"
            ),
            {
                "id": f"trl_{uuid.uuid4().hex}",
                "attempt": attempt_id,
                "condition": trial.condition,
                "repeat": trial.repeat,
                "layer": trial.layer,
                "clean": trial.clean_position,
                "corrupt": trial.corrupt_position,
                "target": trial.target_logit,
                "alternative": trial.alternative_logit,
                "metric": trial.metric,
            },
        )
    _set_status(conn, experiment_id, status)


def trials_for(conn: Connection, attempt_id: str) -> list[Trial]:
    rows = conn.execute(
        text("SELECT * FROM experiment_trials WHERE attempt_id = :id ORDER BY repeat, condition"),
        {"id": attempt_id},
    )
    return [
        Trial(
            condition=r.condition,
            repeat=r.repeat,
            target_logit=r.target_logit,
            alternative_logit=r.alternative_logit,
            layer=r.layer,
            clean_position=r.clean_position,
            corrupt_position=r.corrupt_position,
        )
        for r in rows
    ]


def recover_stale(conn: Connection) -> None:
    """Single worker: anything active at start belongs to an interrupted process."""
    rows = conn.execute(
        text("SELECT id, status FROM experiments WHERE status IN ('running','cancel_requested')")
    ).all()
    for row in rows:
        status = "cancelled" if row.status == "cancel_requested" else "failed"
        latest = attempts(conn, row.id)[-1]
        finish(
            conn,
            row.id,
            latest.id,
            status,
            error_type="CANCELLED" if status == "cancelled" else "WORKER_INTERRUPTED",
        )
