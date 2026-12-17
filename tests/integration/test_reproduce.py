"""A published report re-runs on an empty database; changed values and inputs are caught."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from demo_rag.backends import Backend
from demo_rag.experiments import ground_truth
from experiment_worker.reproduce import Models, ReproduceError, reproduce
from reporting.evidence import collect
from reporting.report import Report, build_report
from sqlalchemy import Engine
from stubs import StubCaptureAdapter, StubModel, StubSAE, seed_full_run

MODELS = Models(
    patch=StubModel, capture=StubCaptureAdapter, sae=StubSAE, encode=StubModel().tokenize
)


@pytest.fixture
def published(engine: Engine, artifact_root: Path, stub_backend: Backend) -> Report:
    run_id = seed_full_run(engine, artifact_root, stub_backend)
    with engine.connect() as conn:
        evidence = collect(conn, artifact_root, run_id, ground_truth("case_0007"))
    assert evidence is not None
    report = build_report(
        evidence, report_id="rep_test", generated_at=datetime.now(UTC).isoformat(), commit="abc"
    )
    # Stub invocations record "rev1"; the real ones carry the pinned revision.
    pinned = [i.model_copy(update={"model_revision": _revision()}) for i in report.invocations]
    return _sign(report.model_copy(update={"invocations": pinned}))


def _revision() -> str:
    from instrumentation.plan import MODEL_REVISION

    return MODEL_REVISION


def _sign(report: Report) -> Report:
    return report.model_copy(update={"report_sha256": report.computed_sha256()})


def test_every_value_matches_on_an_empty_database(
    published: Report, other_engine: Engine, tmp_path: Path
) -> None:
    checks = reproduce(published, other_engine, tmp_path / "again", MODELS)
    assert checks and all(c.ok for c in checks), [c for c in checks if not c.ok]
    names = " ".join(c.name for c in checks)
    assert "delta_patch" in names and "L2 norm" in names and "feature IDs" in names


def test_a_wrong_published_value_is_a_mismatch(
    published: Report, other_engine: Engine, tmp_path: Path
) -> None:
    entry = published.experiments[0]
    assert entry.summary is not None
    wrong = entry.model_copy(update={"summary": {**entry.summary, "delta_patch": 99.0}})
    report = _sign(published.model_copy(update={"experiments": [wrong]}))
    failed = [c for c in reproduce(report, other_engine, tmp_path / "again", MODELS) if not c.ok]
    assert [c.name for c in failed] == ["layer 3 first_divergent: delta_patch"]


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"code_commit": "edited"}, "REPORT_TAMPERED"),
        ({"fixture_manifest_sha256": "0" * 64}, "FIXTURES_CHANGED"),
        ({"sae_revision": "other"}, "REVISION_MISMATCH"),
    ],
)
def test_changed_inputs_are_refused(
    published: Report,
    other_engine: Engine,
    tmp_path: Path,
    change: dict[str, str],
    code: str,
) -> None:
    report = published.model_copy(update=change)
    if code != "REPORT_TAMPERED":
        report = _sign(report)
    with pytest.raises(ReproduceError) as err:
        reproduce(report, other_engine, tmp_path / "again", MODELS)
    assert err.value.code == code


def test_a_manifest_that_resolves_differently_is_refused(
    published: Report, other_engine: Engine, tmp_path: Path
) -> None:
    models = Models(
        patch=StubModel,
        capture=StubCaptureAdapter,
        sae=StubSAE,
        encode=lambda text: [t + 1 for t in StubModel().tokenize(text)],
    )
    with pytest.raises(ReproduceError) as err:
        reproduce(published, other_engine, tmp_path / "again", models)
    assert err.value.code == "MANIFEST_MISMATCH"
