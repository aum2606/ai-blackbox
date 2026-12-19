from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from evidence_store.engine import make_engine
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE1_TABLES = {"runs", "documents", "model_invocations", "retrieval_results", "spans"}
PHASE2_TABLES = {"artifacts", "artifact_lineage", "trace_events"}
PHASE3_TABLES = {"token_sequences", "capture_jobs", "measurements"}
PHASE4_TABLES = {"sae_encodings", "feature_annotations"}
PHASE5_TABLES = {"experiments", "experiment_attempts", "experiment_trials"}
PHASE6_TABLES = {"findings", "finding_evidence", "reports"}
PHASE7_TABLES = {"deletion_audit"}


@pytest.fixture
def db_url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'blackbox.db'}"


def _alembic(url: str) -> Config:
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", url)
    return config


def test_upgrade_then_downgrade(db_url: str) -> None:
    config = _alembic(db_url)
    command.upgrade(config, "head")
    engine = make_engine(db_url)
    assert PHASE1_TABLES | PHASE2_TABLES | PHASE3_TABLES | PHASE4_TABLES <= set(
        inspect(engine).get_table_names()
    )
    engine.dispose()

    command.downgrade(config, "base")
    engine = make_engine(db_url)
    assert set(inspect(engine).get_table_names()) == {"alembic_version"}
    engine.dispose()


def test_every_connection_enforces_foreign_keys_and_wal(db_url: str) -> None:
    command.upgrade(_alembic(db_url), "head")
    engine = make_engine(db_url)
    with engine.connect() as connection:
        assert connection.execute(text("PRAGMA foreign_keys")).scalar() == 1
        assert connection.execute(text("PRAGMA journal_mode")).scalar() == "wal"
        with pytest.raises(IntegrityError):
            connection.execute(
                text(
                    "INSERT INTO model_invocations (id, run_id, model_id, model_revision,"
                    " tokenizer_revision, prompt_sha256, sampling_config_json, neural_access,"
                    " created_at) VALUES ('inv_x','run_missing','m','r','t','h','{}',"
                    "'unavailable','2026-11-17T00:00:00Z')"
                )
            )
    engine.dispose()


def test_phase2_downgrade_restores_phase1_schema(db_url: str) -> None:
    config = _alembic(db_url)
    command.upgrade(config, "head")
    command.downgrade(config, "0001")
    engine = make_engine(db_url)
    tables = set(inspect(engine).get_table_names())
    assert PHASE1_TABLES <= tables and not PHASE2_TABLES & tables
    assert "artifact_id" not in {c["name"] for c in inspect(engine).get_columns("documents")}
    engine.dispose()


def test_artifact_references_are_foreign_keys(db_url: str) -> None:
    command.upgrade(_alembic(db_url), "head")
    engine = make_engine(db_url)
    with engine.connect() as connection, pytest.raises(IntegrityError):
        connection.execute(
            text(
                "INSERT INTO documents (id, corpus_id, doc_key, version, sha256, source_path,"
                " valid_from, artifact_id) VALUES ('doc_x','c','k',1,'h','p','2025-01-01',"
                "'art_missing')"
            )
        )
    engine.dispose()


def test_phase3_downgrade_keeps_phase2_schema(db_url: str) -> None:
    config = _alembic(db_url)
    command.upgrade(config, "head")
    command.downgrade(config, "0002")
    tables = set(inspect(make_engine(db_url)).get_table_names())
    assert PHASE2_TABLES <= tables and not PHASE3_TABLES & tables


def test_measurement_requires_an_existing_artifact_and_job(db_url: str) -> None:
    command.upgrade(_alembic(db_url), "head")
    engine = make_engine(db_url)
    with engine.connect() as connection, pytest.raises(IntegrityError):
        connection.execute(
            text(
                "INSERT INTO measurements (id, capture_job_id, invocation_id, kind, hook_name,"
                " token_position, artifact_id, dtype, shape_json, summary_json, created_at)"
                " VALUES ('m','job_x','inv_x','activation','h',0,'art_x','float32','[1]','{}','t')"
            )
        )
    engine.dispose()


def test_phase4_downgrade_removes_features_and_question_variant(db_url: str) -> None:
    config = _alembic(db_url)
    command.upgrade(config, "head")
    command.downgrade(config, "0003")
    engine = make_engine(db_url)
    assert not PHASE4_TABLES & set(inspect(engine).get_table_names())
    assert "question_variant" not in {c["name"] for c in inspect(engine).get_columns("runs")}
    engine.dispose()


def test_phase5_tables_upgrade_and_downgrade(db_url: str) -> None:
    config = _alembic(db_url)
    command.upgrade(config, "head")
    engine = make_engine(db_url)
    assert PHASE5_TABLES <= set(inspect(engine).get_table_names())
    engine.dispose()
    command.downgrade(config, "0004")
    engine = make_engine(db_url)
    assert not PHASE5_TABLES & set(inspect(engine).get_table_names())
    engine.dispose()


def test_phase6_tables_upgrade_and_downgrade(db_url: str) -> None:
    config = _alembic(db_url)
    command.upgrade(config, "head")
    engine = make_engine(db_url)
    assert PHASE6_TABLES <= set(inspect(engine).get_table_names())
    engine.dispose()
    command.downgrade(config, "0005")
    engine = make_engine(db_url)
    assert not PHASE6_TABLES & set(inspect(engine).get_table_names())
    engine.dispose()


def test_phase7_adds_and_removes_the_retention_columns(db_url: str) -> None:
    config = _alembic(db_url)
    command.upgrade(config, "head")
    engine = make_engine(db_url)
    inspector = inspect(engine)
    assert PHASE7_TABLES <= set(inspector.get_table_names())
    assert "purged_at" in {c["name"] for c in inspector.get_columns("artifacts")}
    assert "content_purged_at" in {c["name"] for c in inspector.get_columns("runs")}
    engine.dispose()
    command.downgrade(config, "0006")
    engine = make_engine(db_url)
    assert not PHASE7_TABLES & set(inspect(engine).get_table_names())
    assert "purged_at" not in {c["name"] for c in inspect(engine).get_columns("artifacts")}
    engine.dispose()
