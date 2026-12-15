"""Phase 4: question variant on runs, SAE encodings and candidate feature annotations.

Revision ID: 0004
Revises: 0003
"""

from alembic import op

revision = "0004"
down_revision = "0003"

_UP = [
    "ALTER TABLE runs ADD COLUMN question_variant INTEGER NOT NULL DEFAULT 0",
    """CREATE TABLE sae_encodings (
      id TEXT PRIMARY KEY,
      measurement_id TEXT NOT NULL REFERENCES measurements(id),
      sae_release TEXT NOT NULL,
      sae_revision TEXT NOT NULL,
      layer INTEGER NOT NULL,
      k INTEGER NOT NULL,
      features_json TEXT NOT NULL,
      relative_error REAL NOT NULL,
      recon_l2_error REAL NOT NULL,
      input_l2_norm REAL NOT NULL,
      created_at TEXT NOT NULL,
      UNIQUE (measurement_id, sae_release)
    )""",
    """CREATE TABLE feature_annotations (
      id TEXT PRIMARY KEY,
      sae_release TEXT NOT NULL,
      sae_revision TEXT NOT NULL,
      layer INTEGER NOT NULL,
      feature_id INTEGER NOT NULL,
      label TEXT NOT NULL,
      labeling_method TEXT NOT NULL,
      status TEXT NOT NULL
        CHECK (status IN ('unverified','human_reviewed','experiment_supported')),
      evidence_json TEXT NOT NULL,
      corpus_sha256 TEXT NOT NULL,
      created_at TEXT NOT NULL,
      UNIQUE (sae_release, layer, feature_id, labeling_method, corpus_sha256)
    )""",
    "CREATE INDEX idx_annotations_feature ON feature_annotations(sae_release, layer, feature_id)",
]
_DOWN = [
    "DROP TABLE feature_annotations",
    "DROP TABLE sae_encodings",
    "ALTER TABLE runs DROP COLUMN question_variant",
]


def upgrade() -> None:
    for statement in _UP:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWN:
        op.execute(statement)
