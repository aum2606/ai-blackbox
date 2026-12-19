"""Backup, loss, restore: nothing is trusted until its hash has been checked."""

import gc
import shutil
from pathlib import Path

import pytest
from blackbox_api.app import create_app
from demo_rag.backends import Backend
from evidence_store.artifacts import get_verified
from evidence_store.backup import BackupError, backup, restore, verify_backup
from evidence_store.engine import make_engine
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from stubs import seed_full_run


@pytest.fixture
def populated(engine: Engine, artifact_root: Path, stub_backend: Backend) -> tuple[Path, str]:
    run_id = seed_full_run(engine, artifact_root, stub_backend)
    report = TestClient(create_app(engine, artifact_root)).post(
        "/v1/reports", json={"run_id": run_id}
    )
    assert report.status_code == 201
    engine.dispose()
    gc.collect()  # Windows refuses to rename a SQLite file while a stray connection lingers
    return artifact_root.parent / "blackbox.db", report.json()["id"]


def test_backup_then_total_loss_then_restore_gives_back_every_verified_artifact(
    populated: tuple[Path, str], artifact_root: Path, tmp_path: Path
) -> None:
    db_path, report_id = populated
    done = backup(db_path, artifact_root, tmp_path / "backup")
    assert done.artifacts > 5 and verify_backup(tmp_path / "backup") == []

    for stale in db_path.parent.glob("blackbox.db*"):
        stale.unlink()
    shutil.rmtree(artifact_root)
    restored = restore(tmp_path / "backup", db_path, artifact_root)
    assert restored == done

    engine = make_engine(f"sqlite:///{db_path}")
    with engine.connect() as conn:
        ids = conn.execute(text("SELECT id FROM artifacts WHERE purged_at IS NULL")).scalars().all()
        for artifact_id in ids:
            get_verified(conn, artifact_root, artifact_id)  # raises if any byte differs
    client = TestClient(create_app(engine, artifact_root))
    assert client.get(f"/v1/reports/{report_id}").status_code == 200
    engine.dispose()


def test_a_damaged_backup_is_refused_and_the_target_is_untouched(
    populated: tuple[Path, str], artifact_root: Path, tmp_path: Path
) -> None:
    db_path, _ = populated
    backup(db_path, artifact_root, tmp_path / "backup")
    victim = next(p for p in (tmp_path / "backup" / "artifacts").rglob("*") if p.is_file())
    victim.write_bytes(b"damaged")
    assert any("does not match its hash" in p for p in verify_backup(tmp_path / "backup"))
    before = db_path.read_bytes()
    with pytest.raises(BackupError) as err:
        restore(tmp_path / "backup", db_path, artifact_root, force=True)
    assert err.value.code == "BACKUP_INVALID" and db_path.read_bytes() == before


def test_a_non_empty_target_needs_force_and_the_old_data_is_kept(
    populated: tuple[Path, str], artifact_root: Path, tmp_path: Path
) -> None:
    db_path, _ = populated
    backup(db_path, artifact_root, tmp_path / "backup")
    with pytest.raises(BackupError) as err:
        restore(tmp_path / "backup", db_path, artifact_root)
    assert err.value.code == "TARGET_NOT_EMPTY"
    restore(tmp_path / "backup", db_path, artifact_root, force=True)
    assert list(db_path.parent.glob("blackbox.db.replaced-*"))
    assert list(artifact_root.parent.glob("artifacts.replaced-*"))


def test_backup_refuses_a_destination_that_already_has_files(
    populated: tuple[Path, str], artifact_root: Path, tmp_path: Path
) -> None:
    db_path, _ = populated
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "x").write_text("x")
    with pytest.raises(BackupError) as err:
        backup(db_path, artifact_root, tmp_path / "taken")
    assert err.value.code == "DESTINATION_NOT_EMPTY"


def test_a_backup_from_before_the_retention_migration_still_verifies(
    tmp_path: Path, artifact_root: Path
) -> None:
    from alembic import command
    from alembic.config import Config

    url = f"sqlite:///{tmp_path / 'old.db'}"
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    config.set_main_option(
        "script_location", str(Path(__file__).resolve().parents[2] / "migrations")
    )
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "0006")
    backup(tmp_path / "old.db", artifact_root, tmp_path / "backup")
    assert verify_backup(tmp_path / "backup") == []
