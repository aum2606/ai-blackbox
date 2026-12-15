from pathlib import Path
from typing import Any

import pytest
from blackbox_api.app import create_app
from demo_rag.backends import Backend
from demo_rag.pipeline import run_case
from demo_rag.retriever import RetrievalFault
from experiment_worker.worker import run_once
from fastapi.testclient import TestClient
from feature_analysis.compare import compare_features
from feature_analysis.release import SAE_RELEASE, SAE_REVISION, FeatureEncoding
from instrumentation.plan import CaptureData, CapturedMeasurement, CapturePlan
from run_registry import features
from sqlalchemy import Engine, text
from trace_ingest.exporter import make_tracer_provider

HOOK = "blocks.3.hook_resid_post"
# What the stub SAE "finds" for each tagged activation.
TOP_K = {"a": ((1, 3.0), (2, 2.0)), "b": ((2, 2.5), (3, 1.0))}


class _Adapter:
    def __init__(self, tag: str) -> None:
        self.tag = tag

    def capture(self, token_ids: list[int], plan: CapturePlan) -> CaptureData:
        return CaptureData(
            measurements=[
                CapturedMeasurement(
                    "activation",
                    HOOK,
                    3,
                    p,
                    "float32",
                    [512],
                    f"{self.tag}-{p}".encode(),
                    {"l2_norm": 1.0, "mean": 0.0, "max_abs": 1.0},
                )  # fmt: skip
                for p in plan.positions
            ],
            argmax_ids=[0, 0, 4, 5, 0],
            max_logit_diff=0.0,
            runtime={"device": "cpu"},
        )


class _SAE:
    def __init__(self, layer: int) -> None:
        self.layer = layer

    def encode_payload(self, payload: bytes) -> FeatureEncoding:
        return FeatureEncoding(TOP_K[payload.decode().split("-")[0]], 0.05, 0.4, 9.0)


def _measurements(
    client: TestClient,
    engine: Engine,
    root: Path,
    backend: Backend,
    tag: str,
    positions: list[int],
    sae: bool = True,
) -> dict[int, str]:
    """One run plus one capture; returns measurement ID by token position."""
    tracer = make_tracer_provider(engine).get_tracer("test")
    fault: RetrievalFault = "none" if tag == "a" else "stale_version"
    run = run_case(engine, tracer, root, "case_0007", fault, capture_content=True, backend=backend)
    invocation = client.get(f"/v1/runs/{run.run_id}").json()["invocations"][0]["id"]
    body = {"hooks": [HOOK], "token_positions": positions, "sae": sae}
    client.post(f"/v1/invocations/{invocation}/captures", json=body)
    run_once(engine, root, lambda: _Adapter(tag), sae_factory=_SAE)
    listed = client.get(f"/v1/invocations/{invocation}/measurements").json()
    return {m["token_position"]: m["id"] for m in listed}


def _invocation_of(engine: Engine) -> str:
    with engine.connect() as conn:
        return str(conn.execute(text("SELECT id FROM model_invocations")).scalar_one())


@pytest.fixture
def client(engine: Engine, artifact_root: Path) -> TestClient:
    return TestClient(create_app(engine, artifact_root))


def _error(response: Any, status: int, code: str) -> None:
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code


def test_features_are_measured_and_labels_are_inferred_and_unverified(
    client: TestClient, engine: Engine, artifact_root: Path, stub_backend: Backend
) -> None:
    ids = _measurements(client, engine, artifact_root, stub_backend, "a", [2])
    with engine.begin() as conn:
        features.upsert_annotation(
            conn, sae_release=SAE_RELEASE, sae_revision=SAE_REVISION, layer=3, feature_id=2,
            label='tokens: " cap" x5', labeling_method="fixture_max_activation_v1",
            evidence=[{"case_id": "case_0007", "position": 4}], corpus_sha256="c" * 64,
        )  # fmt: skip
    body = client.get(f"/v1/measurements/{ids[2]}/features").json()
    assert body["evidence_class"] == "measured" and body["layer"] == 3
    unlabelled, labelled = body["features"]
    assert unlabelled["annotation"] is None
    assert labelled["annotation"]["status"] == "unverified"
    assert labelled["annotation"]["evidence_class"] == "inferred"
    assert labelled["annotation"]["evidence"][0]["case_id"] == "case_0007"


def test_missing_measurement_or_encoding_are_distinct_errors(
    client: TestClient, engine: Engine, artifact_root: Path, stub_backend: Backend
) -> None:
    ids = _measurements(client, engine, artifact_root, stub_backend, "a", [2], sae=False)
    _error(client.get("/v1/measurements/mea_x/features"), 404, "MEASUREMENT_NOT_FOUND")
    _error(client.get(f"/v1/measurements/{ids[2]}/features"), 404, "ENCODING_NOT_FOUND")


def test_comparison_is_aligned_at_the_final_prompt_token_only(
    client: TestClient, engine: Engine, artifact_root: Path, stub_backend: Backend
) -> None:
    a = _measurements(client, engine, artifact_root, stub_backend, "a", [0, 2])
    listed = client.get(f"/v1/invocations/{_invocation_of(engine)}/measurements").json()
    assert {m["token_position"]: m["final_prompt_token"] for m in listed} == {0: False, 2: True}
    b = _measurements(client, engine, artifact_root, stub_backend, "b", [0, 2])
    result = client.get("/v1/feature-comparisons", params={"a": a[2], "b": b[2]}).json()
    assert result["evidence_class"] == "measured"
    assert result["jaccard"] == pytest.approx(1 / 3)
    assert [s["feature_id"] for s in result["shared"]] == [2]
    assert [f["feature_id"] for f in result["only_a"]] == [1]
    assert [f["feature_id"] for f in result["only_b"]] == [3]
    assert (result["a"]["retrieval_fault"], result["b"]["retrieval_fault"]) == (
        "none",
        "stale_version",
    )
    _error(
        client.get("/v1/feature-comparisons", params={"a": a[0], "b": b[0]}),
        422,
        "ALIGNMENT_AMBIGUOUS",
    )


def test_empty_feature_sets_compare_as_identical() -> None:
    assert compare_features([], []).jaccard == 1.0
    assert compare_features([(1, 1.0)], []).jaccard == 0.0


def test_measurements_have_no_encoding_rows_without_sae(
    client: TestClient, engine: Engine, artifact_root: Path, stub_backend: Backend
) -> None:
    _measurements(client, engine, artifact_root, stub_backend, "a", [2], sae=False)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM sae_encodings")).scalar_one() == 0
