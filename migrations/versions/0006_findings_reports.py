"""Phase 6: findings, their evidence links, and exported reports.

Revision ID: 0006
Revises: 0005
"""

from alembic import op

revision = "0006"
down_revision = "0005"

_UP = [
    """CREATE TABLE reports (
      id TEXT PRIMARY KEY,
      run_id TEXT NOT NULL REFERENCES runs(id),
      report_version TEXT NOT NULL,
      report_sha256 TEXT NOT NULL,
      json_artifact_id TEXT NOT NULL REFERENCES artifacts(id),
      markdown_artifact_id TEXT NOT NULL REFERENCES artifacts(id),
      created_at TEXT NOT NULL
    )""",
    """CREATE TABLE findings (
      id TEXT PRIMARY KEY,
      run_id TEXT NOT NULL REFERENCES runs(id),
      template TEXT NOT NULL,
      evidence_class TEXT NOT NULL
        CHECK (evidence_class IN ('observed','measured','inferred','intervened')),
      claim TEXT NOT NULL,
      caveats_json TEXT NOT NULL,
      author TEXT,
      created_at TEXT NOT NULL
    )""",
    """CREATE TABLE finding_evidence (
      finding_id TEXT NOT NULL REFERENCES findings(id),
      evidence_type TEXT NOT NULL CHECK (evidence_type IN ('run','invocation','document',
        'measurement','encoding','annotation','experiment','attempt','artifact','report')),
      evidence_id TEXT NOT NULL,
      PRIMARY KEY (finding_id, evidence_type, evidence_id)
    )""",
    "CREATE INDEX idx_findings_run ON findings(run_id)",
    "CREATE INDEX idx_reports_run ON reports(run_id)",
]
_DOWN_TABLES = ["finding_evidence", "findings", "reports"]


def upgrade() -> None:
    for statement in _UP:
        op.execute(statement)


def downgrade() -> None:
    for table in _DOWN_TABLES:
        op.execute(f"DROP TABLE {table}")
