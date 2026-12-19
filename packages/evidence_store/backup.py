"""Backup and restore of the database plus artifacts, verified by hash before anything is replaced.

Stop the API and workers before a backup is taken or restored (runbook): SQLite's online backup is
consistent, but the artifact folder is copied file by file.
"""

import hashlib
import json
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

DB_NAME = "blackbox.db"
ARTIFACTS_NAME = "artifacts"
MANIFEST_NAME = "BACKUP.json"


class BackupError(Exception):
    """A backup or restore was refused; ``code`` says why."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Summary:
    artifacts: int
    bytes: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def backup(db_path: Path, artifact_root: Path, destination: Path) -> Summary:
    if destination.exists() and any(destination.iterdir()):
        raise BackupError("DESTINATION_NOT_EMPTY", f"{destination} already has files")
    destination.mkdir(parents=True, exist_ok=True)
    source = sqlite3.connect(db_path)
    copy = sqlite3.connect(destination / DB_NAME)
    try:
        source.backup(copy)  # a consistent snapshot, even if the file is in WAL mode
    finally:
        copy.close()
        source.close()
    if artifact_root.exists():
        shutil.copytree(artifact_root, destination / ARTIFACTS_NAME)
    else:
        (destination / ARTIFACTS_NAME).mkdir()
    files = [p for p in (destination / ARTIFACTS_NAME).rglob("*") if p.is_file()]
    summary = Summary(len(files), sum(p.stat().st_size for p in files))
    (destination / MANIFEST_NAME).write_text(
        json.dumps(
            {
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "database_sha256": _sha256(destination / DB_NAME),
                "artifact_files": summary.artifacts,
                "artifact_bytes": summary.bytes,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def verify_backup(source: Path) -> list[str]:
    """Every problem found; empty means the backup is whole and consistent."""
    database = source / DB_NAME
    try:
        manifest = json.loads((source / MANIFEST_NAME).read_text(encoding="utf-8"))
        database_ok = _sha256(database) == manifest["database_sha256"]
    except (OSError, ValueError, KeyError):
        return ["the backup manifest or database is missing or unreadable"]
    problems = [] if database_ok else ["the database file does not match its recorded hash"]
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        if connection.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            problems.append("the database failed SQLite's integrity check")
        columns = {row[1] for row in connection.execute("PRAGMA table_info(artifacts)")}
        # A backup from before migration 0007 has no purged_at: nothing in it was ever purged.
        live = "WHERE purged_at IS NULL" if "purged_at" in columns else ""
        rows = connection.execute(
            f"SELECT id, sha256, relative_path FROM artifacts {live}"  # noqa: S608
        ).fetchall()
    finally:
        connection.close()
    root = (source / ARTIFACTS_NAME).resolve()
    for artifact_id, sha256, relative in rows:
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            problems.append(f"artifact {artifact_id} is missing")
        elif _sha256(path) != sha256:
            problems.append(f"artifact {artifact_id} does not match its hash")
    return problems


def restore(source: Path, db_path: Path, artifact_root: Path, *, force: bool = False) -> Summary:
    """Verify first; refuse a non-empty target unless ``force`` (the old data is renamed, kept)."""
    problems = verify_backup(source)
    if problems:
        raise BackupError("BACKUP_INVALID", "; ".join(problems[:5]))
    occupied = db_path.exists() or (artifact_root.exists() and any(artifact_root.iterdir()))
    if occupied and not force:
        raise BackupError("TARGET_NOT_EMPTY", "the target has data; use --force to replace it")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    staged_db = db_path.with_name(db_path.name + ".restoring")
    staged_artifacts = artifact_root.with_name(artifact_root.name + ".restoring")
    for staged in (staged_db, staged_artifacts):
        if staged.is_dir():
            shutil.rmtree(staged)
        else:
            staged.unlink(missing_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / DB_NAME, staged_db)
    shutil.copytree(source / ARTIFACTS_NAME, staged_artifacts)
    # Only now is anything replaced; the old data is renamed, never deleted.
    for old in (
        db_path,
        db_path.with_name(db_path.name + "-wal"),
        db_path.with_name(db_path.name + "-shm"),
    ):
        if old.exists():
            old.rename(old.with_name(f"{old.name}.replaced-{stamp}"))
    if artifact_root.exists():
        artifact_root.rename(artifact_root.with_name(f"{artifact_root.name}.replaced-{stamp}"))
    staged_db.replace(db_path)
    staged_artifacts.replace(artifact_root)
    files = [p for p in artifact_root.rglob("*") if p.is_file()]
    return Summary(len(files), sum(p.stat().st_size for p in files))
