from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from demo_rag.backends import Generation
from evidence_store.engine import make_engine, upgrade_database
from sqlalchemy import Engine


@pytest.fixture
def artifact_root(tmp_path: Path) -> Path:
    return tmp_path / "artifacts"  # kept apart from the database file in tmp_path


def _migrated_engine(path: Path) -> Engine:
    """Engine on a fresh, fully migrated SQLite file."""
    url = f"sqlite:///{path}"
    upgrade_database(url)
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
