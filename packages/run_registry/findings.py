"""Stored findings and their evidence links (ADD §5.3). A finding never exists without evidence."""

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import Connection, text

# Evidence type -> the table its ID must exist in.
EVIDENCE_TABLES = {
    "run": "runs",
    "invocation": "model_invocations",
    "document": "documents",
    "measurement": "measurements",
    "encoding": "sae_encodings",
    "annotation": "feature_annotations",
    "experiment": "experiments",
    "attempt": "experiment_attempts",
    "artifact": "artifacts",
    "report": "reports",
}


class EvidenceError(Exception):
    """A finding pointed at nothing; ``code`` is the structured error type."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.code = "EVIDENCE_NOT_FOUND"


@dataclass(frozen=True)
class NoteRecord:
    id: str
    claim: str
    author: str
    created_at: str


def store_finding(
    conn: Connection,
    *,
    run_id: str,
    template: str,
    evidence_class: str,
    claim: str,
    caveats: Sequence[str],
    evidence: Sequence[tuple[str, str]],
    author: str | None = None,
) -> str:
    """``evidence`` is ``(type, id)`` pairs; every one must point at an existing row."""
    if not evidence:
        raise EvidenceError("a finding needs at least one evidence link")
    for kind, evidence_id in evidence:
        table = EVIDENCE_TABLES.get(kind)
        # The table name comes from the fixed map above, never from input.
        found = (
            table
            and conn.execute(
                text(f"SELECT 1 FROM {table} WHERE id = :id"),  # noqa: S608
                {"id": evidence_id},
            ).first()
        )
        if not found:
            raise EvidenceError(f"no {kind} {evidence_id!r}")
    finding_id = f"fnd_{uuid.uuid4().hex}"
    conn.execute(
        text(
            "INSERT INTO findings (id, run_id, template, evidence_class, claim, caveats_json,"
            " author, created_at) VALUES (:id, :run, :template, :class, :claim, :caveats,"
            " :author, :now)"
        ),
        {
            "id": finding_id,
            "run": run_id,
            "template": template,
            "class": evidence_class,
            "claim": claim,
            "caveats": json.dumps(list(caveats)),
            "author": author,
            "now": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        },
    )
    for kind, evidence_id in dict.fromkeys(evidence):
        conn.execute(
            text(
                "INSERT INTO finding_evidence (finding_id, evidence_type, evidence_id)"
                " VALUES (:finding, :type, :id)"
            ),
            {"finding": finding_id, "type": kind, "id": evidence_id},
        )
    return finding_id


def list_notes(conn: Connection, run_id: str) -> list[NoteRecord]:
    rows = conn.execute(
        text(
            "SELECT id, claim, author, created_at FROM findings"
            " WHERE run_id = :run AND template = 'note' ORDER BY created_at, id"
        ),
        {"run": run_id},
    )
    return [NoteRecord(r.id, r.claim, r.author, r.created_at) for r in rows]
