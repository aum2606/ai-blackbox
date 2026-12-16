from pathlib import Path
from typing import Any

import pytest
from blackbox_api.app import create_app
from experiment_worker.experiments import run_experiment_once
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from stubs import StubModel

BODY = {"case_id": "case_0007", "layer": 3, "site": "first_divergent"}


@pytest.fixture
def client(engine: Engine, artifact_root: Path) -> TestClient:
    return TestClient(create_app(engine, artifact_root, lambda: StubModel().tokenize))


def _error(response: Any, status: int, code: str) -> None:
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code


def test_submission_stores_the_full_manifest_and_deduplicates(client: TestClient) -> None:
    first = client.post("/v1/experiments", json=BODY)
    assert first.status_code == 202
    experiment = first.json()
    assert experiment["status"] == "queued" and experiment["attempts"][0]["attempt_number"] == 1
    manifest = experiment["manifest"]
    assert manifest["protocol_version"] == "0.1.0" and manifest["repeats"] == 5
    assert manifest["metric"]["target_token_id"] != manifest["metric"]["alternative_token_id"]
    assert manifest["model"]["revision"] and manifest["clean_prompt_sha256"]
    assert client.post("/v1/experiments", json=BODY).json()["id"] == experiment["id"]
    other = client.post("/v1/experiments", json={**BODY, "layer": 4}).json()
    assert other["id"] != experiment["id"]
    listed = client.get("/v1/experiments", params={"case_id": "case_0007"}).json()
    assert [e["id"] for e in listed] == [experiment["id"], other["id"]]
    assert client.get("/v1/experiments", params={"case_id": "case_0001"}).json() == []


@pytest.mark.parametrize(
    ("changes", "status", "code"),
    [
        ({"site": "suffix:999"}, 422, "ALIGNMENT_AMBIGUOUS"),
        ({"layer": 9}, 422, "HOOK_UNSUPPORTED"),
        ({"case_id": "case_9999"}, 404, "CASE_NOT_FOUND"),
        ({"repeats": 0}, 422, "VALIDATION_ERROR"),
        ({"metric": "anything"}, 422, "VALIDATION_ERROR"),
    ],
)
def test_bad_submissions_are_refused_and_nothing_is_queued(
    client: TestClient, changes: dict[str, Any], status: int, code: str
) -> None:
    _error(client.post("/v1/experiments", json={**BODY, **changes}), status, code)
    assert client.get("/v1/experiments").json() == []


def test_results_are_labelled_intervened_and_carry_every_trial(
    client: TestClient, engine: Engine, artifact_root: Path
) -> None:
    experiment_id = client.post("/v1/experiments", json=BODY).json()["id"]
    _error(client.get(f"/v1/experiments/{experiment_id}/results"), 404, "RESULTS_NOT_AVAILABLE")
    run_experiment_once(engine, artifact_root, StubModel)
    results = client.get(f"/v1/experiments/{experiment_id}/results").json()
    assert results["evidence_class"] == "intervened"
    assert results["claim"].startswith("Patching layer 3 at first_divergent changed the metric by")
    assert results["claim"].endswith("in this setup (controls passed).")
    assert len(results["trials"]) == 25 and results["summary"]["delta_patch"] == 2.0
    artifact = client.get(f"/v1/artifacts/{results['result_artifact_id']}").json()
    assert artifact["verified"] is True
    detail = client.get(f"/v1/experiments/{experiment_id}").json()
    assert detail["status"] == "completed" and detail["attempts"][0]["summary"]["repeats"] == 5


def test_cancel_and_unknown_experiment(client: TestClient) -> None:
    experiment_id = client.post("/v1/experiments", json=BODY).json()["id"]
    assert client.post(f"/v1/experiments/{experiment_id}/cancel").json()["status"] == "cancelled"
    _error(client.post(f"/v1/experiments/{experiment_id}/cancel"), 409, "NOT_CANCELLABLE")
    _error(client.get("/v1/experiments/exp_x"), 404, "EXPERIMENT_NOT_FOUND")
    _error(client.post("/v1/experiments/exp_x/cancel"), 404, "EXPERIMENT_NOT_FOUND")


def test_missing_tokenizer_is_a_structured_503(engine: Engine, artifact_root: Path) -> None:
    from blackbox_api.errors import ApiError

    def unavailable() -> Any:
        raise ApiError(503, "MODEL_ASSET_UNAVAILABLE", "the pinned tokenizer could not be loaded")

    client = TestClient(create_app(engine, artifact_root, unavailable))
    _error(client.post("/v1/experiments", json=BODY), 503, "MODEL_ASSET_UNAVAILABLE")
