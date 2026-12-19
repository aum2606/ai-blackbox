"""Phase 7: retention. Purged markers on artifacts and runs, and a permanent deletion audit.

Revision ID: 0007
Revises: 0006
"""

from alembic import op

revision = "0007"
down_revision = "0006"

_UP = [
    "ALTER TABLE artifacts ADD COLUMN purged_at TEXT",
    "ALTER TABLE runs ADD COLUMN content_purged_at TEXT",
    """CREATE TABLE deletion_audit (
      id TEXT PRIMARY KEY,
      subject_type TEXT NOT NULL CHECK (subject_type IN ('artifact','run_answer')),
      subject_id TEXT NOT NULL,
      sha256 TEXT,
      category TEXT,
      reason TEXT NOT NULL,
      rule TEXT NOT NULL,
      deleted_at TEXT NOT NULL
    )""",
    "CREATE INDEX idx_audit_subject ON deletion_audit(subject_type, subject_id)",
]
_DOWN = [
    "DROP TABLE deletion_audit",
    "ALTER TABLE runs DROP COLUMN content_purged_at",
    "ALTER TABLE artifacts DROP COLUMN purged_at",
]


def upgrade() -> None:
    for statement in _UP:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWN:
        op.execute(statement)
