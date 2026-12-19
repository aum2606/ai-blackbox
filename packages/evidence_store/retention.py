"""Raw-content retention (ADD §5.4, ADR-015): expire, delete, and leave a permanent audit row.

Expires: prompt snapshots, token-ID sequences, captured tensors, and stored answer text.
Kept: fixture documents (synthetic, also in git), experiment results, reports, summaries, hashes.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy import Connection, text

# Artifacts that hold run content; anything also used as a document, result or report is excluded.
_RAW_CONTENT = """
SELECT prompt_artifact_id FROM model_invocations WHERE prompt_artifact_id IS NOT NULL
UNION SELECT artifact_id FROM token_sequences
UNION SELECT artifact_id FROM measurements
"""
_KEPT = """
SELECT artifact_id FROM documents WHERE artifact_id IS NOT NULL
UNION SELECT result_artifact_id FROM experiment_attempts WHERE result_artifact_id IS NOT NULL
UNION SELECT json_artifact_id FROM reports UNION SELECT markdown_artifact_id FROM reports
"""


@dataclass(frozen=True)
class PurgeResult:
    artifacts: int
    answers: int
    bytes_freed: int
    dry_run: bool


def _iso(moment: datetime) -> str:
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def purge(
    conn: Connection, root: Path, *, now: datetime, days: int, dry_run: bool = False
) -> PurgeResult:
    """Delete expired raw content. With ``dry_run`` nothing is changed and counts are returned."""
    cutoff = _iso(now - timedelta(days=days))
    rule = f"RETENTION_RAW_DAYS={days}"
    expired = conn.execute(
        text(
            f"SELECT id, sha256, category, relative_path, nbytes FROM artifacts"  # noqa: S608
            f" WHERE purged_at IS NULL AND created_at < :cutoff AND id IN ({_RAW_CONTENT})"
            f" AND id NOT IN ({_KEPT})"
        ),
        {"cutoff": cutoff},
    ).all()
    answers = conn.execute(
        text("SELECT id FROM runs WHERE answer_text IS NOT NULL AND started_at < :cutoff"),
        {"cutoff": cutoff},
    ).all()
    result = PurgeResult(len(expired), len(answers), sum(row.nbytes for row in expired), dry_run)
    if dry_run:
        return result

    stamp = _iso(now)
    audit = (
        "INSERT INTO deletion_audit (id, subject_type, subject_id, sha256, category, reason,"
        " rule, deleted_at) VALUES (:id, :type, :subject, :sha, :category, 'retention_expired',"
        " :rule, :now)"
    )
    resolved = root.resolve()
    for row in expired:
        path = (root / row.relative_path).resolve()
        if path.is_relative_to(resolved):  # never delete outside the store
            path.unlink(missing_ok=True)  # also finishes a purge that was interrupted
        conn.execute(
            text("UPDATE artifacts SET purged_at = :now WHERE id = :id"),
            {"now": stamp, "id": row.id},
        )
        conn.execute(
            text(audit),
            {
                "id": f"del_{uuid.uuid4().hex}",
                "type": "artifact",
                "subject": row.id,
                "sha": row.sha256,
                "category": row.category,
                "rule": rule,
                "now": stamp,
            },
        )
    for row in answers:
        conn.execute(text("UPDATE runs SET answer_text = NULL WHERE id = :id"), {"id": row.id})
        conn.execute(
            text(audit),
            {
                "id": f"del_{uuid.uuid4().hex}",
                "type": "run_answer",
                "subject": row.id,
                "sha": None,
                "category": None,
                "rule": rule,
                "now": stamp,
            },
        )
    # Every run that lost anything is marked, so replay is reported as unavailable, not broken.
    conn.execute(
        text(
            "UPDATE runs SET content_purged_at = :now WHERE content_purged_at IS NULL AND ("  # noqa: S608
            " id IN (SELECT run_id FROM model_invocations WHERE prompt_artifact_id IN"
            "   (SELECT id FROM artifacts WHERE purged_at IS NOT NULL))"
            " OR id IN (SELECT i.run_id FROM model_invocations i JOIN token_sequences t"
            "   ON t.invocation_id = i.id WHERE t.artifact_id IN"
            "   (SELECT id FROM artifacts WHERE purged_at IS NOT NULL))"
            " OR id IN (SELECT i.run_id FROM model_invocations i JOIN measurements m"
            "   ON m.invocation_id = i.id WHERE m.artifact_id IN"
            "   (SELECT id FROM artifacts WHERE purged_at IS NOT NULL))"
            " OR id IN (SELECT subject_id FROM deletion_audit WHERE subject_type = 'run_answer'))"
        ),
        {"now": stamp},
    )
    return result
