"""Phase 5: experiments, attempts and trials.

Revision ID: 0005
Revises: 0004
"""

from alembic import op

revision = "0005"
down_revision = "0004"

_STATUS = (
    "('queued','running','completed','failed','blocked_resource','cancel_requested','cancelled')"
)

_UP = [
    f"""CREATE TABLE experiments (
      id TEXT PRIMARY KEY,
      manifest_json TEXT NOT NULL,
      manifest_sha256 TEXT NOT NULL UNIQUE,
      protocol_version TEXT NOT NULL,
      status TEXT NOT NULL CHECK (status IN {_STATUS}),
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    )""",
    f"""CREATE TABLE experiment_attempts (
      id TEXT PRIMARY KEY,
      experiment_id TEXT NOT NULL REFERENCES experiments(id),
      attempt_number INTEGER NOT NULL,
      status TEXT NOT NULL CHECK (status IN {_STATUS}),
      error_type TEXT,
      alignment_json TEXT,
      summary_json TEXT,
      result_artifact_id TEXT REFERENCES artifacts(id),
      started_at TEXT,
      ended_at TEXT,
      UNIQUE (experiment_id, attempt_number)
    )""",
    """CREATE TABLE experiment_trials (
      id TEXT PRIMARY KEY,
      attempt_id TEXT NOT NULL REFERENCES experiment_attempts(id),
      condition TEXT NOT NULL
        CHECK (condition IN ('clean','corrupt','patch','sham','random_site')),
      repeat INTEGER NOT NULL,
      layer INTEGER,
      clean_position INTEGER,
      corrupt_position INTEGER,
      target_logit REAL NOT NULL,
      alternative_logit REAL NOT NULL,
      metric REAL NOT NULL
    )""",
    "CREATE INDEX idx_attempts_experiment ON experiment_attempts(experiment_id)",
    "CREATE INDEX idx_trials_attempt ON experiment_trials(attempt_id)",
]
_DOWN_TABLES = ["experiment_trials", "experiment_attempts", "experiments"]


def upgrade() -> None:
    for statement in _UP:
        op.execute(statement)


def downgrade() -> None:
    for table in _DOWN_TABLES:
        op.execute(f"DROP TABLE {table}")
