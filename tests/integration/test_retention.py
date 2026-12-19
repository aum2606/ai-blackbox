"""Raw content expires, is audited, and every reader says so instead of failing obscurely."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from blackbox_api.app import create_app
from demo_rag.backends import Backend
from demo_rag.experiments import ground_truth
from evidence_store.artifacts import ArtifactError, get_verified
from evidence_store.retention import purge
from fastapi.testclient import TestClient
from reporting.evidence import collect
from reporting.findings import derive, missing_data
from sqlalchemy import Connection, Engine, text
from stubs import seed_full_run

NOW = datetime.now(UTC)
OLD = (NOW - timedelta(days=40)).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _age_everything(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("UPDATE artifacts SET created_at = :t"), {"t": OLD})
        conn.execute(text("UPDATE runs SET started_at = :t"), {"t": OLD})


def _audit(conn: Connection) -> list[tuple[str, str]]:
    rows = conn.execute(text("SELECT subject_type, rule FROM deletion_audit ORDER BY id")).all()
    return [(r.subject_type, r.rule) for r in rows]


def test_a_dry_run_changes_nothing_and_a_purge_deletes_only_expired_raw_content(
    engine: Engine, artifact_root: Path, stub_backend: Backend
) -> None:
    run_id = seed_full_run(engine, artifact_root, stub_backend)
    files_before = {p for p in artifact_root.rglob("*") if p.is_file()}
    with engine.begin() as conn:  # nothing is old yet: nothing expires
        assert purge(conn, artifact_root, now=NOW, days=30).artifacts == 0
    _age_everything(engine)

    with engine.begin() as conn:
        preview = purge(conn, artifact_root, now=NOW, days=30, dry_run=True)
    # 4 artifacts: the prompt, the prompt and output token IDs, and the tensor
    assert preview.dry_run and preview.artifacts == 4 and preview.answers == 1
    assert {p for p in artifact_root.rglob("*") if p.is_file()} == files_before
    with engine.connect() as conn:
        assert _audit(conn) == []

    with engine.begin() as conn:
        done = purge(conn, artifact_root, now=NOW, days=30)
    assert (done.artifacts, done.answers) == (4, 1)
    gone = files_before - {p for p in artifact_root.rglob("*") if p.is_file()}
    assert len(gone) == done.artifacts and done.bytes_freed > 0

    with engine.connect() as conn:
        assert _audit(conn).count(("artifact", "RETENTION_RAW_DAYS=30")) == 4
        assert ("run_answer", "RETENTION_RAW_DAYS=30") in _audit(conn)
        row = conn.execute(
            text("SELECT answer_text, content_purged_at FROM runs WHERE id = :r"), {"r": run_id}
        ).one()
        assert row.answer_text is None and row.content_purged_at is not None
        kept = conn.execute(
            text(
                "SELECT count(*) FROM artifacts WHERE purged_at IS NULL AND id IN"
                " (SELECT artifact_id FROM documents UNION"
                "  SELECT result_artifact_id FROM experiment_attempts)"
            )
        ).scalar_one()
        assert kept >= 3  # fixture documents and the experiment result survive
        purged_id = conn.execute(
            text("SELECT id FROM artifacts WHERE purged_at IS NOT NULL LIMIT 1")
        ).scalar_one()
        with pytest.raises(ArtifactError) as err:
            get_verified(conn, artifact_root, purged_id)
        assert err.value.code == "ARTIFACT_PURGED"
    with engine.begin() as conn:  # a second purge has nothing left to do
        assert purge(conn, artifact_root, now=NOW, days=30).artifacts == 0


def test_after_a_purge_the_api_and_reports_say_replay_is_unavailable(
    engine: Engine, artifact_root: Path, stub_backend: Backend
) -> None:
    run_id = seed_full_run(engine, artifact_root, stub_backend)
    client = TestClient(create_app(engine, artifact_root))
    invocation = client.get(f"/v1/runs/{run_id}").json()["invocations"][0]["id"]
    _age_everything(engine)
    with engine.begin() as conn:
        purge(conn, artifact_root, now=NOW, days=30)

    run = client.get(f"/v1/runs/{run_id}").json()
    assert run["answer"]["purged"] is True and run["answer"]["text"] is None
    measurement = client.get(f"/v1/invocations/{invocation}/measurements").json()[0]
    artifact = client.get(f"/v1/artifacts/{measurement['artifact_id']}").json()
    assert artifact["purged"] is True and artifact["integrity_error"] == "ARTIFACT_PURGED"
    refused = client.post(
        f"/v1/invocations/{invocation}/captures",
        json={"hooks": ["blocks.3.hook_resid_post"], "token_positions": [0]},
    )
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "REPLAY_UNAVAILABLE"

    with engine.connect() as conn:
        evidence = collect(conn, artifact_root, run_id, ground_truth("case_0007"))
    assert evidence is not None
    claims = " ".join(f.claim for f in derive(evidence))
    assert "tensor purged by retention" in claims and "FAILED" not in claims
    assert any("retention rule" in item for item in missing_data(evidence))
