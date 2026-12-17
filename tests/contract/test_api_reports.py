from pathlib import Path
from typing import Any

import pytest
from blackbox_api.app import create_app
from demo_rag.backends import Backend
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from stubs import seed_full_run


@pytest.fixture
def client(engine: Engine, artifact_root: Path) -> TestClient:
    return TestClient(create_app(engine, artifact_root))


def _error(response: Any, status: int, code: str) -> None:
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code


def test_findings_notes_and_missing_data(
    client: TestClient, engine: Engine, artifact_root: Path, stub_backend: Backend
) -> None:
    run_id = seed_full_run(engine, artifact_root, stub_backend)
    body = client.get(f"/v1/runs/{run_id}/findings").json()
    assert {f["template"] for f in body["findings"]} >= {"retrieval.version", "experiment.effect"}
    assert all(f["evidence"] for f in body["findings"]) and body["missing_data"] == []

    note = client.post(
        f"/v1/runs/{run_id}/notes", json={"author": " R. Searcher ", "text": " Stale source. "}
    )
    assert note.status_code == 201
    assert note.json()["author"] == "R. Searcher" and note.json()["evidence_class"] == "inferred"
    assert client.get(f"/v1/runs/{run_id}/findings").json()["findings"][-1]["claim"] == (
        "Stale source."
    )


@pytest.mark.parametrize(
    "note",
    [
        {"author": "", "text": "x"},
        {"author": "a", "text": "   "},
        {"author": "a", "text": "x" * 2001},
        {"author": "a", "text": "x", "evidence_class": "observed"},
    ],
)
def test_invalid_notes_are_refused(client: TestClient, note: dict[str, str]) -> None:
    _error(client.post("/v1/runs/run_x/notes", json=note), 422, "VALIDATION_ERROR")


def test_report_export_list_and_download(
    client: TestClient, engine: Engine, artifact_root: Path, stub_backend: Backend
) -> None:
    run_id = seed_full_run(engine, artifact_root, stub_backend)
    created = client.post("/v1/reports", json={"run_id": run_id})
    assert created.status_code == 201
    report_id = created.json()["id"]
    assert [r["id"] for r in client.get("/v1/reports", params={"run_id": run_id}).json()] == [
        report_id
    ]
    report = client.get(f"/v1/reports/{report_id}").json()
    assert report["report_sha256"] == created.json()["report_sha256"]
    assert report["run"]["run_id"] == run_id
    markdown = client.get(f"/v1/reports/{report_id}/markdown")
    assert markdown.headers["content-type"].startswith("text/markdown")
    assert report["report_sha256"] in markdown.text

    for path in artifact_root.rglob("*"):  # damage the stored JSON report
        if path.is_file() and report_id.encode() in path.read_bytes():
            path.write_bytes(b"{}")
    _error(client.get(f"/v1/reports/{report_id}"), 500, "ARTIFACT_INTEGRITY_ERROR")


def test_unknown_run_and_report_are_404(client: TestClient) -> None:
    _error(client.get("/v1/runs/run_x/findings"), 404, "RUN_NOT_FOUND")
    _error(client.post("/v1/reports", json={"run_id": "run_x"}), 404, "RUN_NOT_FOUND")
    _error(client.get("/v1/reports/rep_x"), 404, "REPORT_NOT_FOUND")
    _error(client.get("/v1/reports/rep_x/markdown"), 404, "REPORT_NOT_FOUND")
