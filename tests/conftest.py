from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from demo_rag.backends import Generation
from evidence_store.engine import make_engine
from sqlalchemy import Engine

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def artifact_root(tmp_path: Path) -> Path:
    return tmp_path / "artifacts"  # kept apart from the database file in tmp_path


def _migrated_engine(path: Path) -> Engine:
    """Engine on a fresh, fully migrated SQLite file."""
    url = f"sqlite:///{path}"
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "head")
    return make_engine(url)


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    engine = _migrated_engine(tmp_path / "blackbox.db")
    yield engine
    engine.dispose()


@pytest.fixture
def other_engine(tmp_path: Path) -> Iterator[Engine]:
    """A second, unrelated database: for re-running a stored manifest from scratch."""
    engine = _migrated_engine(tmp_path / "other.db")
    yield engine
    engine.dispose()


class StubBackend:
    """Stands in for a real model: fixed answer and token IDs, so tests need no torch."""

    model_id = "stub-real"
    model_revision = "rev1"
    tokenizer_revision = "tok1"
    neural_access = "available"
    sampling_config: dict[str, Any] = {"do_sample": False}  # noqa: RUF012 - read-only

    def generate(self, prompt: str, document_text: str) -> Generation:
        return Generation("some answer", [1, 2, 3], [4, 5])


@pytest.fixture
def stub_backend() -> StubBackend:
    return StubBackend()
